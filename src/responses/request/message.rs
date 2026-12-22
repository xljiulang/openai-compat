use super::super::media::image_url_part;
use super::{json, TranslationOptions, Value};

pub(super) fn append_reasoning(target: &mut Option<String>, next: Option<String>) {
    let Some(next) = next.filter(|text| !text.trim().is_empty()) else {
        return;
    };
    match target {
        Some(existing) if !existing.is_empty() => {
            existing.push_str("\n\n");
            existing.push_str(&next);
        }
        _ => *target = Some(next),
    }
}

pub(super) fn append_message_text(message: &mut Value, text: &str) {
    match message.get_mut("content") {
        Some(Value::String(content)) => {
            if !content.is_empty() {
                content.push_str("\n\n");
            }
            content.push_str(text);
        }
        Some(Value::Array(parts)) => {
            parts.push(json!({ "type": "text", "text": text }));
        }
        _ => message["content"] = json!(text),
    }
}

pub(super) fn merge_assistant_content(message: &mut Value, content: Value) {
    let is_empty = |value: &Value| {
        value.is_null()
            || value.as_str().is_some_and(str::is_empty)
            || value.as_array().is_some_and(Vec::is_empty)
    };
    if is_empty(&content) {
        return;
    }
    if is_empty(&message["content"]) {
        message["content"] = content;
        return;
    }

    let previous = message["content"].take();
    message["content"] = match (previous, content) {
        (Value::String(mut previous), Value::String(content)) => {
            if !previous.is_empty() {
                previous.push('\n');
            }
            previous.push_str(&content);
            Value::String(previous)
        }
        (Value::Array(mut parts), Value::Array(more)) => {
            parts.extend(more);
            Value::Array(parts)
        }
        (Value::Array(mut parts), Value::String(content)) => {
            parts.push(json!({ "type": "text", "text": content }));
            Value::Array(parts)
        }
        (Value::String(previous), Value::Array(mut more)) => {
            let mut parts = vec![json!({ "type": "text", "text": previous })];
            parts.append(&mut more);
            Value::Array(parts)
        }
        (previous, content) => {
            let mut parts = Vec::new();
            if !is_empty(&previous) {
                parts.push(previous);
            }
            parts.push(content);
            Value::Array(parts)
        }
    };
}

pub(super) fn message_content(item: &Value, options: TranslationOptions) -> Value {
    let direct_part = matches!(
        item.get("type").and_then(Value::as_str),
        Some("input_text" | "input_image" | "input_file" | "input_audio")
    );
    let direct = direct_part.then(|| vec![item.clone()]);
    let parts = if let Some(parts) = direct.as_deref() {
        parts
    } else {
        let Some(parts) = item
            .get("content")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
        else {
            return item
                .get("content")
                .cloned()
                .unwrap_or_else(|| Value::String(String::new()));
        };
        parts
    };
    let has_non_text = parts.iter().any(|part| {
        matches!(
            part.get("type").and_then(Value::as_str),
            Some("input_image" | "input_file" | "input_audio")
        )
    });
    if !has_non_text {
        return Value::String(
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join(""),
        );
    }
    let content: Vec<Value> = parts
        .iter()
        .filter_map(|part| chat_content_part(part, options))
        .collect();
    if content
        .iter()
        .all(|part| part.get("type").and_then(Value::as_str) == Some("text"))
    {
        Value::String(
            content
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
        )
    } else {
        Value::Array(content)
    }
}

pub(in crate::responses) fn chat_content_part(
    part: &Value,
    options: TranslationOptions,
) -> Option<Value> {
    match part.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text") => part
            .get("text")
            .and_then(Value::as_str)
            .map(|text| json!({ "type": "text", "text": text })),
        Some("refusal") => part
            .get("refusal")
            .and_then(Value::as_str)
            .map(|text| json!({ "type": "text", "text": text })),
        Some("input_image") => {
            if let Some(mut image) = part
                .get("image_url")
                .and_then(image_url_part)
                .filter(|_| options.media_capabilities().supports_image_url())
            {
                if image.pointer("/image_url/detail").is_none() {
                    if let Some(detail) = part
                        .get("detail")
                        .and_then(Value::as_str)
                        .filter(|detail| matches!(*detail, "auto" | "low" | "high"))
                    {
                        image["image_url"]["detail"] = json!(detail);
                    }
                }
                Some(image)
            } else if part.get("image_url").is_some()
                && !options.media_capabilities().supports_image_url()
            {
                Some(json!({
                    "type": "text",
                    "text": "[image input omitted: upstream model does not support image URL input]"
                }))
            } else if let Some(file_id) = part
                .get("file_id")
                .and_then(Value::as_str)
                .filter(|file_id| !file_id.is_empty())
            {
                Some(json!({
                    "type": "text",
                    "text": format!("[image input file_id cannot be resolved: {file_id}]")
                }))
            } else {
                Some(json!({
                    "type": "text",
                    "text": "[image input unavailable]"
                }))
            }
        }
        Some("input_file") => {
            let filename = part
                .get("filename")
                .and_then(Value::as_str)
                .unwrap_or("attachment");
            if !options.supports_file_input() {
                return Some(json!({
                    "type": "text",
                    "text": format!("[file attachment omitted: {filename}; upstream model does not support file input]")
                }));
            }
            let mut file = json!({ "filename": filename });
            if let Some(file_id) = part.get("file_id").and_then(Value::as_str) {
                file["file_id"] = json!(file_id);
            }
            if let Some(file_data) = part.get("file_data").and_then(Value::as_str) {
                file["file_data"] = json!(file_data);
            }
            if file.get("file_id").is_none() && file.get("file_data").is_none() {
                return Some(json!({
                    "type": "text",
                    "text": format!("[file attachment unavailable: {filename}]")
                }));
            }
            Some(json!({ "type": "file", "file": file }))
        }
        Some("input_audio") => {
            let Some(audio) = part.get("input_audio") else {
                return Some(json!({
                    "type": "text",
                    "text": "[audio attachment unavailable]"
                }));
            };
            if !options.supports_audio_input() {
                return Some(json!({
                    "type": "text",
                    "text": "[audio attachment omitted; upstream model does not support audio input]"
                }));
            }
            Some(json!({
                "type": "input_audio",
                "input_audio": audio.clone()
            }))
        }
        _ => None,
    }
}

pub(super) fn reasoning_item_text(item: &Value) -> Option<String> {
    let collect = |parts: Option<&Vec<Value>>| {
        let text = parts?
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n");
        (!text.trim().is_empty()).then_some(text)
    };
    collect(item.get("summary").and_then(Value::as_array))
        .or_else(|| collect(item.get("content").and_then(Value::as_array)))
}

pub(in crate::responses) fn value_to_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}
