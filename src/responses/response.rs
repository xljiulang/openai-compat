use super::{
    gen_id, json, normalize_tool_search_arguments, reasoning_text, unix_now, ToolShape,
    TranslationEvent, Value,
};
use crate::CompatError;
use std::borrow::Cow;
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
// The translation order is the response contract: reasoning first, then text,
// then tool calls. Keeping it linear makes each emitted item auditable.
#[allow(clippy::too_many_lines)]
// The cleaner is owned so callers can pass a temporary `Arc` without binding it.
#[allow(clippy::needless_pass_by_value)]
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
            TranslationEvent::ResponseFailed { response } => {
                let error = response
                    .get("error")
                    .and_then(Value::as_object)
                    .map(|error| {
                        CompatError::new(
                            crate::ErrorKind::Upstream,
                            error
                                .get("code")
                                .and_then(Value::as_str)
                                .unwrap_or("upstream_error"),
                            error
                                .get("type")
                                .and_then(Value::as_str)
                                .unwrap_or("upstream_error"),
                            error
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("upstream Chat response failed"),
                        )
                    })
                    .unwrap_or_else(|| {
                        CompatError::new(
                            crate::ErrorKind::Upstream,
                            "upstream_error",
                            "upstream_error",
                            "upstream Chat response failed",
                        )
                    });
                self.failure = Some(error);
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

#[allow(dead_code)]
pub(crate) fn chat_to_responses_with_cleaner_legacy(
    chat: &Value,
    model: &str,
    shape: &ToolShape,
    cleaner: Option<ResponseCleaner>,
) -> Result<Value, CompatError> {
    let chat_id = chat
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("chatcmpl-local");
    let response_id = format!("resp_{}", chat_id.trim_start_matches("chatcmpl-"));
    let mut output = Vec::new();
    let mut finish_reason = None;
    let upstream_model = chat
        .get("model")
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .unwrap_or(model);
    let choices = chat.get("choices").and_then(Value::as_array);
    if choices.is_some_and(|choices| choices.len() > 1) {
        return Err(CompatError::new(
            crate::ErrorKind::Upstream,
            "multiple_choices_unsupported",
            "upstream_error",
            "upstream returned multiple choices for a single Responses translation",
        ));
    }
    if let Some(choice) = choices.and_then(|choices| choices.first()) {
        let message = choice.get("message").cloned().unwrap_or_else(|| json!({}));
        finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(str::to_string);
        let mut content_parts = Vec::new();
        let mut inline_reasoning = None;
        match message.get("content") {
            Some(Value::String(content)) => {
                let (reasoning, answer) = split_leading_think_block(content);
                inline_reasoning = reasoning;
                let text = clean_text(cleaner.as_ref(), &answer);
                push_output_text(&mut content_parts, text.as_ref());
            }
            Some(Value::Array(parts)) => {
                for part in parts {
                    match part.get("type").and_then(Value::as_str) {
                        Some("text" | "output_text") => {
                            if let Some(text) = part.get("text").and_then(Value::as_str) {
                                let (reasoning, answer) = split_leading_think_block(text);
                                if inline_reasoning.is_none() {
                                    inline_reasoning = reasoning;
                                }
                                let text = clean_text(cleaner.as_ref(), &answer);
                                push_output_text(&mut content_parts, text.as_ref());
                            }
                        }
                        Some("refusal") => {
                            if let Some(refusal) = part.get("refusal").and_then(Value::as_str) {
                                if !refusal.is_empty() {
                                    content_parts.push(json!({
                                        "type": "refusal",
                                        "refusal": refusal
                                    }));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        if let Some(refusal) = message
            .get("refusal")
            .and_then(Value::as_str)
            .filter(|refusal| !refusal.is_empty())
        {
            content_parts.push(json!({
                "type": "refusal",
                "refusal": refusal
            }));
        }

        if let Some(reasoning) = reasoning_text(&message).or(inline_reasoning) {
            output.push(json!({
                "id": gen_id("rs"),
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": reasoning }]
            }));
        }
        if !content_parts.is_empty() {
            output.push(json!({
                "id": gen_id("msg"),
                "type": "message",
                "role": message
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("assistant"),
                "status": "completed",
                "content": content_parts
            }));
        }
        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
            for (index, call) in calls.iter().enumerate() {
                output.push(translate_tool_call(call, shape, index)?);
            }
        } else if let Some(function_call) = message
            .get("function_call")
            .filter(|value| crate::has_legacy_function_call(value))
        {
            if let Some(item) = translate_legacy_function_call(function_call)? {
                output.push(item);
            }
        }
    }
    let incomplete_reason = match finish_reason.as_deref() {
        Some("length") => Some("max_output_tokens"),
        Some("content_filter" | "sensitive") => Some("content_filter"),
        None if !output.is_empty() => Some("max_output_tokens"),
        None => {
            return Err(CompatError::new(
                crate::ErrorKind::Upstream,
                "upstream_server_error",
                "server_error",
                "upstream Chat completion has neither output nor finish_reason",
            ));
        }
        _ => None,
    };
    let status = if incomplete_reason.is_some() {
        "incomplete"
    } else {
        "completed"
    };
    let mut response = json!({
        "id": response_id,
        "object": "response",
        "created_at": chat.get("created").and_then(Value::as_u64).unwrap_or_else(unix_now),
        "status": status,
        "model": upstream_model,
        "output": output,
        "error": null,
        "usage": usage_to_responses(chat.get("usage"))
    });
    if let Some(reason) = incomplete_reason {
        response["incomplete_details"] = json!({ "reason": reason });
    }
    if let Some(fingerprint) = chat
        .get("system_fingerprint")
        .filter(|value| !value.is_null())
    {
        response["system_fingerprint"] = fingerprint.clone();
    }
    Ok(response)
}

#[allow(dead_code)]
fn clean_text<'a>(cleaner: Option<&ResponseCleaner>, text: &'a str) -> Cow<'a, str> {
    cleaner.map_or(Cow::Borrowed(text), |cleaner| {
        Cow::Owned(cleaner.as_ref()(text))
    })
}

#[allow(dead_code)]
fn push_output_text(parts: &mut Vec<Value>, text: &str) {
    if !text.is_empty() {
        parts.push(json!({
            "type": "output_text",
            "text": text,
            "annotations": []
        }));
    }
}

#[allow(dead_code)]
fn split_leading_think_block(text: &str) -> (Option<String>, String) {
    super::inline_think::split_leading_think_block(text).map_or_else(
        || (None, text.to_string()),
        |(reasoning, answer)| ((!reasoning.trim().is_empty()).then_some(reasoning), answer),
    )
}

#[allow(dead_code)]
fn translate_legacy_function_call(function_call: &Value) -> Result<Option<Value>, CompatError> {
    let Some(name) = function_call
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())
    else {
        return Err(CompatError::new(
            crate::ErrorKind::Upstream,
            "upstream_tool_call_dropped",
            "upstream_error",
            "upstream function_call is missing its function name",
        ));
    };
    let raw_arguments = function_call
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or("");
    let arguments = if raw_arguments.trim().is_empty() {
        "{}".to_string()
    } else {
        raw_arguments.to_string()
    };
    if !serde_json::from_str::<Value>(&arguments).is_ok_and(|value| value.is_object()) {
        return Err(CompatError::new(
            crate::ErrorKind::Upstream,
            "malformed_tool_call_arguments",
            "upstream_error",
            "upstream function_call arguments are not a JSON object",
        ));
    }
    Ok(Some(json!({
        "id": gen_id("fc"),
        "type": "function_call",
        "status": "completed",
        "call_id": function_call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map_or_else(|| gen_id("call"), str::to_string),
        "name": name,
        "arguments": arguments
    })))
}

#[allow(dead_code)]
pub(super) fn translate_tool_call(
    call: &Value,
    shape: &ToolShape,
    index: usize,
) -> Result<Value, CompatError> {
    let mut call_id = call
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if call_id.is_empty() {
        call_id = format!("call_{index}");
    }
    let raw_name = call
        .pointer("/function/name")
        .and_then(Value::as_str)
        .unwrap_or("");
    if raw_name.is_empty() {
        return Err(CompatError::new(
            crate::ErrorKind::Upstream,
            "upstream_tool_call_dropped",
            "upstream_error",
            "upstream tool call is missing its function name",
        ));
    }
    let arguments = call
        .pointer("/function/arguments")
        .and_then(Value::as_str)
        .unwrap_or("");
    let (name, namespace) = shape.resolve(raw_name);
    if shape.is_tool_search(&name) {
        let arguments = normalize_tool_search_arguments(arguments);
        return Ok(json!({
            "id": gen_id("tsc"),
            "type": "tool_search_call",
            "status": "completed",
            "call_id": call_id,
            "execution": "client",
            "arguments": arguments
        }));
    }
    if shape.is_custom(&name) || shape.custom.contains(&name) {
        return Ok(json!({
            "id": gen_id("ctc"),
            "type": "custom_tool_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "input": custom_tool_input(arguments)
        }));
    }
    let arguments = if arguments.trim().is_empty() {
        "{}".to_string()
    } else {
        arguments.to_string()
    };
    if !serde_json::from_str::<Value>(&arguments).is_ok_and(|value| value.is_object()) {
        return Err(CompatError::new(
            crate::ErrorKind::Upstream,
            "malformed_tool_call_arguments",
            "server_error",
            format!("tool call arguments for {name} are not a JSON object"),
        ));
    }
    let mut item = json!({
        "id": gen_id("fc"),
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": name,
        "arguments": arguments
    });
    if let Some(namespace) = namespace {
        item["namespace"] = json!(namespace);
    }
    if let Some(extra) = call
        .get("extra_content")
        .filter(|value| value.as_object().is_some_and(|extra| !extra.is_empty()))
    {
        item["extra_content"] = extra.clone();
    }
    Ok(item)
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
