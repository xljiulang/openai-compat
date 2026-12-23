//! Extraction of images embedded in tool outputs.
//!
//! Responses tool results may carry `input_image` parts. Chat Completions has
//! no place for media inside a `role: tool` message, so an untranslated image
//! would be serialized as a base64 string: the model cannot see it and the
//! prompt balloon well past the context budget. Media is stripped from the tool
//! content and re-attached to a user message emitted right after the tool turn
//! ends.

use super::request::message::value_to_text;
use super::{json, TranslationOptions, Value};

/// Placeholder replacing an image that was moved out of a tool result.
pub(super) const TOOL_MEDIA_MOVED: &str =
    "Tool output media was moved to the following user message by openai-compat.";
const TOOL_IMAGE_OMITTED: &str =
    "[image input omitted: upstream model does not support image URL input]";

/// Data URLs shorter than this stay inline; they are almost certainly icons or
/// sample values rather than an image the model needs to look at.
const MIN_INLINE_DATA_URL_BYTES: usize = 8 * 1024;

/// Guards against pathological nesting in hostile tool output.
const MAX_MEDIA_DEPTH: usize = 32;

/// Strips images from a tool output, queueing them for the next user message.
///
/// Returns the rewritten tool content when media was found, or `None` so the
/// caller can fall back to its byte-stable serialization.
pub(super) fn extract_tool_output_media(
    output: &Value,
    call_id: &str,
    media: &mut Vec<Value>,
    options: TranslationOptions,
) -> Option<String> {
    if !contains_tool_media(output, options, 0) {
        return None;
    }
    let mut owned = output.clone();
    let mut parts = Vec::new();
    let outcome = strip_media(&mut owned, &mut parts, 0, options);
    if outcome.rewrites == 0 {
        return None;
    }
    if outcome.queued > 0 {
        media.push(json!({
            "type": "text",
            "text": format!("[media output of tool call {call_id}]")
        }));
        media.extend(parts);
    }
    Some(value_to_text(&owned))
}

fn contains_tool_media(value: &Value, options: TranslationOptions, depth: usize) -> bool {
    if depth > MAX_MEDIA_DEPTH {
        return false;
    }
    match value {
        Value::String(text) => {
            if data_url_image(text).is_some() {
                return true;
            }
            let trimmed = text.trim();
            (trimmed.starts_with('{') || trimmed.starts_with('['))
                && serde_json::from_str::<Value>(trimmed)
                    .is_ok_and(|parsed| contains_tool_media(&parsed, options, depth + 1))
        }
        Value::Array(items) => items
            .iter()
            .any(|item| contains_tool_media(item, options, depth + 1)),
        Value::Object(object) => {
            chat_media_part(object, options).is_some()
                || object
                    .get("content")
                    .is_some_and(|content| contains_tool_media(content, options, depth + 1))
        }
        _ => false,
    }
}

/// Emits queued tool media as a single user message.
///
/// Must only be called at a tool turn boundary: an interleaved user message
/// would break `repair_tool_pairing`'s contiguous `role: tool` scan.
pub(super) fn flush_tool_media(messages: &mut Vec<Value>, media: &mut Vec<Value>) {
    if media.is_empty() {
        return;
    }
    messages.push(json!({
        "role": "user",
        "content": Value::Array(std::mem::take(media))
    }));
}

fn strip_media(
    value: &mut Value,
    parts: &mut Vec<Value>,
    depth: usize,
    options: TranslationOptions,
) -> StripOutcome {
    if depth > MAX_MEDIA_DEPTH {
        return StripOutcome::default();
    }
    let current = std::mem::replace(value, Value::Null);
    let (rewritten, outcome) = match current {
        Value::String(text) => strip_media_string(&text, parts, depth, options),
        Value::Array(mut items) => {
            let mut outcome = StripOutcome::default();
            for item in &mut items {
                outcome = outcome.plus(strip_media(item, parts, depth + 1, options));
            }
            (Value::Array(items), outcome)
        }
        Value::Object(mut object) => {
            if let Some(part) = chat_media_part(&object, options) {
                match part {
                    ToolMediaPart::Forward(part) => {
                        parts.push(part);
                        (
                            json!({ "type": "text", "text": TOOL_MEDIA_MOVED }),
                            StripOutcome {
                                rewrites: 1,
                                queued: 1,
                            },
                        )
                    }
                    ToolMediaPart::Omit(text) => (
                        Value::String(text),
                        StripOutcome {
                            rewrites: 1,
                            queued: 0,
                        },
                    ),
                }
            } else {
                // Only `content` is traversed: an unrelated business payload
                // may legitimately contain an `image_url` field.
                let outcome = match object.get_mut("content") {
                    Some(content) => strip_media(content, parts, depth + 1, options),
                    None => StripOutcome::default(),
                };
                (Value::Object(object), outcome)
            }
        }
        other => (other, StripOutcome::default()),
    };
    *value = rewritten;
    outcome
}

#[derive(Clone, Copy, Default)]
struct StripOutcome {
    rewrites: usize,
    queued: usize,
}

impl StripOutcome {
    fn plus(self, other: Self) -> Self {
        Self {
            rewrites: self.rewrites.saturating_add(other.rewrites),
            queued: self.queued.saturating_add(other.queued),
        }
    }
}

fn strip_media_string(
    text: &str,
    parts: &mut Vec<Value>,
    depth: usize,
    options: TranslationOptions,
) -> (Value, StripOutcome) {
    if let Some(part) = data_url_image(text) {
        return if options.media_capabilities().supports_image_url() {
            parts.push(part);
            (
                Value::String(TOOL_MEDIA_MOVED.to_string()),
                StripOutcome {
                    rewrites: 1,
                    queued: 1,
                },
            )
        } else {
            (
                Value::String(TOOL_IMAGE_OMITTED.to_string()),
                StripOutcome {
                    rewrites: 1,
                    queued: 0,
                },
            )
        };
    }
    let trimmed = text.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        if let Ok(mut parsed) = serde_json::from_str::<Value>(trimmed) {
            let outcome = strip_media(&mut parsed, parts, depth + 1, options);
            if outcome.rewrites > 0 {
                return (Value::String(parsed.to_string()), outcome);
            }
        }
    }
    (Value::String(text.to_string()), StripOutcome::default())
}

fn data_url_image(text: &str) -> Option<Value> {
    let url = text.trim();
    if url.len() < MIN_INLINE_DATA_URL_BYTES {
        return None;
    }
    if !url.starts_with("data:image/") || !url.contains(";base64,") {
        return None;
    }
    Some(json!({ "type": "image_url", "image_url": { "url": url } }))
}

enum ToolMediaPart {
    Forward(Value),
    Omit(String),
}

fn chat_media_part(
    object: &serde_json::Map<String, Value>,
    options: TranslationOptions,
) -> Option<ToolMediaPart> {
    match object.get("type").and_then(Value::as_str) {
        Some("input_image" | "image_url") => {
            object
                .get("image_url")
                .and_then(image_url_part)
                .map(|image| {
                    if options.media_capabilities().supports_image_url() {
                        ToolMediaPart::Forward(image)
                    } else {
                        ToolMediaPart::Omit(TOOL_IMAGE_OMITTED.to_string())
                    }
                })
        }
        Some("input_file" | "input_audio") => {
            let part = super::request::message::chat_content_part(
                &Value::Object(object.clone()),
                options,
            )?;
            if part.get("type").and_then(Value::as_str) == Some("text") {
                Some(ToolMediaPart::Omit(
                    part.get("text")
                        .and_then(Value::as_str)
                        .unwrap_or(TOOL_IMAGE_OMITTED)
                        .to_string(),
                ))
            } else {
                Some(ToolMediaPart::Forward(part))
            }
        }
        _ => None,
    }
}

pub(super) fn contains_unsupported_tool_image(
    value: &Value,
    options: TranslationOptions,
    depth: usize,
) -> bool {
    if depth > MAX_MEDIA_DEPTH || options.media_capabilities().supports_image_url() {
        return false;
    }
    match value {
        Value::String(text) => {
            if data_url_image(text).is_some() {
                return true;
            }
            let trimmed = text.trim();
            (trimmed.starts_with('{') || trimmed.starts_with('['))
                && serde_json::from_str::<Value>(trimmed).is_ok_and(|parsed| {
                    contains_unsupported_tool_image(&parsed, options, depth + 1)
                })
        }
        Value::Array(items) => items
            .iter()
            .any(|item| contains_unsupported_tool_image(item, options, depth + 1)),
        Value::Object(object) => {
            (matches!(
                object.get("type").and_then(Value::as_str),
                Some("input_image" | "image_url")
            ) && object.get("image_url").and_then(image_url_part).is_some())
                || object.get("content").is_some_and(|content| {
                    contains_unsupported_tool_image(content, options, depth + 1)
                })
        }
        _ => false,
    }
}

pub(super) fn image_url_part(value: &Value) -> Option<Value> {
    let image = match value {
        Value::String(url) => json!({ "url": url }),
        Value::Object(object) => {
            let url = object.get("url").and_then(Value::as_str)?;
            let mut image = json!({ "url": url });
            if let Some(detail) = object
                .get("detail")
                .and_then(Value::as_str)
                .filter(|detail| matches!(*detail, "auto" | "low" | "high"))
            {
                image["detail"] = json!(detail);
            }
            image
        }
        _ => return None,
    };
    if image["url"].as_str().is_none_or(str::is_empty) {
        return None;
    }
    Some(json!({ "type": "image_url", "image_url": image }))
}
