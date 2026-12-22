use super::{json, ToolShape, TranslationEvent, Value};
use crate::CompatError;
use std::sync::Arc;

/// Cleanup applied to assistant text before it reaches the client.
///
/// It is called for non-streaming content and for every streaming text delta.
/// The closure may capture per-request configuration, so two concurrent
/// requests can use different rules.
pub type ResponseCleaner = Arc<dyn Fn(&str) -> String + Send + Sync>;

/// Translates a non-streaming Chat completion into a Responses object.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::Upstream`] when the completion carries neither
/// output nor a finish reason, or when a tool call's arguments are not a JSON
/// object.
pub fn chat_to_responses(
    chat: &Value,
    model: &str,
    shape: &ToolShape,
) -> Result<Value, CompatError> {
    chat_to_responses_with_cleaner(chat, model, shape, None)
}

/// Translates a Chat completion with an optional assistant-text cleaner.
///
/// # Errors
///
/// Same as [`chat_to_responses`].
pub fn chat_to_responses_with_cleaner(
    chat: &Value,
    model: &str,
    shape: &ToolShape,
    cleaner: Option<ResponseCleaner>,
) -> Result<Value, CompatError> {
    let mut normalizer = super::normalize::ChatEventNormalizer::with_shape_and_cleaner(
        format!(
            "resp_{}",
            chat.get("id")
                .and_then(Value::as_str)
                .unwrap_or("chatcmpl-local")
                .trim_start_matches("chatcmpl-")
        ),
        model.to_string(),
        shape.clone(),
        cleaner,
    );
    let events = normalizer.push_completion(chat)?;
    let mut collector = ResponsesResponseCollector::new();
    for event in &events {
        collector.push(event);
    }
    collector.finish()
}

/// Collects protocol-neutral translation events into one Responses response.
#[derive(Debug, Default)]
pub struct ResponsesResponseCollector {
    response: Option<Value>,
    failure: Option<CompatError>,
}

impl ResponsesResponseCollector {
    /// Creates an empty collector.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one normalized translation event.
    pub fn push(&mut self, event: &TranslationEvent) {
        match event {
            TranslationEvent::ResponseCompleted { response } => {
                self.response = Some(response.clone());
            }
            TranslationEvent::ResponseIncomplete { response, reason } => {
                let mut response = response.clone();
                response["status"] = Value::String("incomplete".to_string());
                response["incomplete_details"] = json!({ "reason": reason });
                self.response = Some(response);
            }
            TranslationEvent::ResponseFailed { error, .. } => {
                self.failure = Some(error.clone());
            }
            _ => {}
        }
    }

    /// Finishes collection and returns the terminal Responses object.
    ///
    /// # Errors
    ///
    /// Returns the normalized upstream error when a failed event was received,
    /// or an incomplete-stream error when no terminal event was provided.
    pub fn finish(self) -> Result<Value, CompatError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let mut response = self.response.ok_or_else(|| {
            CompatError::new(
                crate::ErrorKind::IncompleteStream,
                "incomplete_stream",
                "upstream_error",
                "translation events ended without a terminal response",
            )
        })?;
        merge_adjacent_message_items(&mut response);
        Ok(response)
    }
}

fn merge_adjacent_message_items(response: &mut Value) {
    let Some(output) = response.get_mut("output").and_then(Value::as_array_mut) else {
        return;
    };
    let mut index = 0;
    while index + 1 < output.len() {
        let can_merge = output[index].get("type").and_then(Value::as_str) == Some("message")
            && output[index + 1].get("type").and_then(Value::as_str) == Some("message")
            && output[index].get("role").and_then(Value::as_str)
                == output[index + 1].get("role").and_then(Value::as_str);
        if !can_merge {
            index += 1;
            continue;
        }
        let next_content = output[index + 1]
            .get("content")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if let Some(content) = output[index]
            .get_mut("content")
            .and_then(Value::as_array_mut)
        {
            content.extend(next_content);
        }
        output.remove(index + 1);
    }
}

pub(super) fn custom_tool_input(arguments: &str) -> String {
    let arguments = arguments.trim();
    if arguments.is_empty() {
        return String::new();
    }
    serde_json::from_str::<Value>(arguments)
        .ok()
        .and_then(|value| {
            value
                .get("input")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| {
                    value
                        .as_object()
                        .filter(|object| object.is_empty())
                        .map(|_| String::new())
                })
        })
        .unwrap_or_else(|| arguments.to_string())
}

/// Maps Chat token usage fields to Responses usage fields.
///
/// Responses clients read every counter unconditionally, so missing upstream
/// usage is reported as zeros instead of an empty object. Chat-native field
/// names win over Responses-style ones, and non-numeric values are treated as
/// absent rather than forwarded.
pub fn usage_to_responses(usage: Option<&Value>) -> Value {
    let Some(usage) = usage.and_then(Value::as_object) else {
        return zero_usage();
    };
    let input_tokens = first_number(usage, &["prompt_tokens", "input_tokens"]).unwrap_or(0);
    let output_tokens = first_number(usage, &["completion_tokens", "output_tokens"]).unwrap_or(0);
    let total_tokens =
        first_number(usage, &["total_tokens"]).unwrap_or(input_tokens + output_tokens);
    let direct_cache_read =
        number(usage.get("cache_read_input_tokens")).filter(|tokens| *tokens > 0);
    let cached_tokens = direct_cache_read
        .or_else(|| {
            nested_number(usage, "prompt_tokens_details", "cached_tokens")
                .filter(|tokens| *tokens > 0)
        })
        .or_else(|| {
            nested_number(usage, "input_tokens_details", "cached_tokens")
                .filter(|tokens| *tokens > 0)
        })
        .or_else(|| number(usage.get("prompt_cache_hit_tokens")).filter(|tokens| *tokens > 0))
        .unwrap_or(0);
    let cache_write_tokens = nested_number(usage, "prompt_tokens_details", "cache_write_tokens")
        .or_else(|| nested_number(usage, "input_tokens_details", "cache_write_tokens"))
        .or_else(|| number(usage.get("cache_creation_input_tokens")))
        .unwrap_or(0);
    let reasoning_tokens = nested_number(usage, "completion_tokens_details", "reasoning_tokens")
        .or_else(|| nested_number(usage, "output_tokens_details", "reasoning_tokens"))
        .unwrap_or(0);
    let mut input_details = json!({ "cached_tokens": cached_tokens });
    if cache_write_tokens > 0 {
        input_details["cache_write_tokens"] = json!(cache_write_tokens);
    }
    let mut result = json!({
        "input_tokens": input_tokens,
        "input_tokens_details": input_details,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "output_tokens_details": { "reasoning_tokens": reasoning_tokens }
    });
    if let Some(cache_read) = direct_cache_read {
        result["cache_read_input_tokens"] = json!(cache_read);
    }
    if cache_write_tokens > 0 {
        result["cache_creation_input_tokens"] = json!(cache_write_tokens);
    }
    result
}

fn zero_usage() -> Value {
    json!({
        "input_tokens": 0,
        "input_tokens_details": { "cached_tokens": 0 },
        "output_tokens": 0,
        "total_tokens": 0,
        "output_tokens_details": { "reasoning_tokens": 0 }
    })
}

fn first_number(usage: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<u64> {
    keys.iter()
        .find_map(|key| usage.get(*key).and_then(Value::as_u64))
}

fn number(value: Option<&Value>) -> Option<u64> {
    value.and_then(Value::as_u64)
}

fn nested_number(usage: &serde_json::Map<String, Value>, outer: &str, inner: &str) -> Option<u64> {
    usage
        .get(outer)
        .and_then(|details| details.get(inner))
        .and_then(Value::as_u64)
}
