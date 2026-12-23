use crate::error::normalize_chat_error;
use crate::error::{CompatError, ErrorKind};
use crate::reasoning::{reasoning_text, ReasoningState, REASONING_STATE_FIELD};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};

#[derive(Default)]
struct AggregateToolCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
    saw_arguments: bool,
}

#[derive(Default)]
struct AggregateChoice {
    content: String,
    content_parts: Vec<Value>,
    reasoning_content: String,
    reasoning_state: Option<ReasoningState>,
    refusal: String,
    has_content: bool,
    tool_calls: BTreeMap<usize, AggregateToolCall>,
    legacy_function_call: Option<AggregateToolCall>,
    finish_reason: Option<String>,
}

/// Incremental Chat SSE to complete Chat completion aggregator.
#[non_exhaustive]
pub struct ChatCompletionAccumulator {
    id: Option<String>,
    created: Option<u64>,
    model: Option<String>,
    system_fingerprint: Option<Value>,
    usage: Option<Value>,
    choices: BTreeMap<usize, AggregateChoice>,
    next_tool_key: usize,
    saw_done: bool,
    saw_finish: bool,
    max_bytes: usize,
    bytes_received: usize,
}

impl Default for ChatCompletionAccumulator {
    fn default() -> Self {
        Self::new(crate::DEFAULT_MAX_RESPONSE_BYTES)
    }
}

impl ChatCompletionAccumulator {
    /// Creates an accumulator with an explicit payload byte limit.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        Self {
            id: None,
            created: None,
            model: None,
            system_fingerprint: None,
            usage: None,
            choices: BTreeMap::new(),
            next_tool_key: 0,
            saw_done: false,
            saw_finish: false,
            max_bytes,
            bytes_received: 0,
        }
    }

    /// Consumes one SSE data payload, including `[DONE]`. Payloads observed after
    /// `[DONE]` are ignored without changing the accumulated completion.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::LimitExceeded`] when the accumulated payload passes
    /// the configured limit, [`ErrorKind::Upstream`] when the upstream reports
    /// an error or sends a payload that is not JSON, and
    /// [`ErrorKind::IncompleteStream`] is reported later by
    /// [`ChatCompletionAccumulator::finish`] when the stream ends early.
    // Long but linear chunk decoder; splitting per-field extraction would
    // scatter aggregate state updates that must stay atomic per chunk.
    #[allow(clippy::too_many_lines)]
    pub fn push_data(&mut self, payload: &str) -> Result<(), CompatError> {
        if self.saw_done {
            return Ok(());
        }
        if self.max_bytes == 0 {
            return Err(limit_exceeded());
        }
        if payload.len() > self.max_bytes {
            return Err(limit_exceeded());
        }
        self.bytes_received = self.bytes_received.saturating_add(payload.len());
        if self.bytes_received > self.max_bytes {
            return Err(limit_exceeded());
        }
        if payload == "[DONE]" {
            self.saw_done = true;
            return Ok(());
        }
        let chunk: Value = serde_json::from_str(payload).map_err(|error| {
            CompatError::new(
                ErrorKind::Upstream,
                "upstream_server_error",
                "upstream_error",
                format!("invalid SSE JSON from upstream: {error}"),
            )
        })?;
        if let Some(error) = chunk.get("error").filter(|value| !value.is_null()) {
            return Err(normalized_chat_error(error));
        }
        if chunk.get("choices").is_none() {
            let normalized = normalize_chat_error(Some(&chunk));
            let has_error_shape = chunk.get("detail").is_some()
                || chunk.get("message").is_some()
                || (chunk.get("base_resp").is_some() && chunk.get("usage").is_none());
            if has_error_shape || !matches!(chunk, Value::Object(_)) {
                let mut error = CompatError::new(
                    ErrorKind::Upstream,
                    normalized
                        .code
                        .unwrap_or_else(|| "upstream_error".to_string()),
                    normalized.error_type,
                    normalized.message,
                );
                if let Some(param) = normalized.param {
                    error = error.with_param(param);
                }
                return Err(error);
            }
        }
        if let Some(id) = chunk
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            self.id = Some(id.to_string());
        }
        if let Some(created) = chunk.get("created").and_then(Value::as_u64) {
            self.created = Some(created);
        }
        if let Some(model) = chunk
            .get("model")
            .and_then(Value::as_str)
            .filter(|model| !model.is_empty())
        {
            self.model = Some(model.to_string());
        }
        if let Some(fingerprint) = chunk
            .get("system_fingerprint")
            .filter(|value| !value.is_null())
        {
            self.system_fingerprint = Some(fingerprint.clone());
        }
        if let Some(usage) = chunk.get("usage").filter(|value| !value.is_null()) {
            self.usage = Some(usage.clone());
        }
        for choice in chunk
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let index = choice
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|index| usize::try_from(index).ok())
                .unwrap_or(0);
            let state = self.choices.entry(index).or_default();
            if state.finish_reason.is_some() {
                continue;
            }
            let delta = choice
                .get("delta")
                .or_else(|| choice.get("message"))
                .unwrap_or(&Value::Null);
            match delta.get("content") {
                Some(Value::String(content)) => {
                    state.has_content = true;
                    state.content.push_str(content);
                }
                Some(Value::Array(parts)) => {
                    state.has_content = true;
                    state.content_parts.extend(parts.iter().cloned());
                }
                _ => {}
            }
            if let Some(refusal) = delta
                .get("refusal")
                .and_then(Value::as_str)
                .filter(|refusal| !refusal.is_empty())
            {
                state.refusal.push_str(refusal);
            }
            if let Some(reasoning) = reasoning_text(delta) {
                state.reasoning_content.push_str(&reasoning);
            }
            if let Some(incoming_state) = ReasoningState::capture_from_chat(delta) {
                if let Some(existing_state) = &mut state.reasoning_state {
                    existing_state.merge(incoming_state);
                } else {
                    state.reasoning_state = Some(incoming_state);
                }
            }
            if let Some(function_call) = delta
                .get("function_call")
                .filter(|value| crate::has_legacy_function_call(value))
            {
                let legacy = state
                    .legacy_function_call
                    .get_or_insert_with(Default::default);
                if let Some(name) = function_call.get("name").and_then(Value::as_str) {
                    legacy.name = name.to_string();
                }
                if let Some(arguments) = function_call.get("arguments").and_then(Value::as_str) {
                    legacy.saw_arguments = true;
                    legacy.arguments.push_str(arguments);
                }
            }
            for tool in delta
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let tool_index =
                    aggregate_tool_key(&state.tool_calls, &mut self.next_tool_key, tool);
                let tool_state = state.tool_calls.entry(tool_index).or_default();
                if let Some(id) = tool
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                {
                    tool_state.id = id.to_string();
                }
                if let Some(kind) = tool.get("type").and_then(Value::as_str) {
                    tool_state.kind = kind.to_string();
                }
                if let Some(name) = tool.pointer("/function/name").and_then(Value::as_str) {
                    tool_state.name = name.to_string();
                }
                if let Some(arguments) = tool.pointer("/function/arguments").and_then(Value::as_str)
                {
                    tool_state.saw_arguments = true;
                    tool_state.arguments.push_str(arguments);
                }
            }
            if let Some(reason) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .filter(|reason| !reason.is_empty())
            {
                if state.finish_reason.is_none() {
                    state.finish_reason = Some(reason.to_string());
                    self.saw_finish = true;
                }
            }
        }
        Ok(())
    }

    /// Returns true after a `[DONE]` marker was observed.
    #[must_use]
    pub fn saw_done(&self) -> bool {
        self.saw_done
    }

    /// Builds the standard non-streaming Chat completion.
    ///
    /// # Errors
    ///
    /// Returns [`ErrorKind::IncompleteStream`] when the upstream stream ended
    /// without a completion marker or without usable output, and
    /// [`ErrorKind::Upstream`] when a tool call is missing its name or carries
    /// arguments that are not a JSON object.
    // The validation order is part of the error contract; keeping it linear makes
    // each rejection reason visible in one place.
    #[allow(clippy::too_many_lines)]
    pub fn finish(self, requested_model: &str) -> Result<Value, CompatError> {
        if !self.saw_done && !self.saw_finish {
            return Err(CompatError::new(
                ErrorKind::IncompleteStream,
                "incomplete_stream",
                "upstream_error",
                "upstream SSE ended without a finish chunk or [DONE]",
            ));
        }
        if self.choices.is_empty() {
            return Err(CompatError::new(
                ErrorKind::IncompleteStream,
                "incomplete_stream",
                "upstream_error",
                "upstream SSE completed without usable output",
            ));
        }
        let choices = self
            .choices
            .into_iter()
            .map(|(index, mut choice)| {
                if choice.finish_reason.is_none() {
                    return Err(CompatError::new(
                        ErrorKind::IncompleteStream,
                        "incomplete_stream",
                        "upstream_error",
                        format!("choice {index} produced output without a finish_reason"),
                    ));
                }
                let mut message = json!({
                    "role": "assistant",
                    "content": if !choice.content_parts.is_empty() {
                        let mut parts = Vec::new();
                        if !choice.content.is_empty() {
                            parts.push(json!({"type": "text", "text": choice.content}));
                        }
                        parts.extend(choice.content_parts);
                        Value::Array(parts)
                    } else if choice.has_content {
                        Value::String(choice.content)
                    } else {
                        Value::Null
                    }
                });
                if !choice.reasoning_content.is_empty() {
                    message["reasoning_content"] = Value::String(choice.reasoning_content);
                }
                if let Some(state) = choice.reasoning_state {
                    message[REASONING_STATE_FIELD] = state.to_extension();
                }
                if !choice.refusal.is_empty() {
                    message["refusal"] = Value::String(choice.refusal);
                }
                if !choice.tool_calls.is_empty() {
                    let mut calls = Vec::with_capacity(choice.tool_calls.len());
                    let mut used_call_ids = choice
                        .tool_calls
                        .values()
                        .map(|tool| tool.id.clone())
                        .filter(|id| !id.is_empty())
                        .collect::<HashSet<_>>();
                    for (tool_index, tool) in choice.tool_calls {
                        if tool.name.is_empty() {
                            return Err(CompatError::new(
                                ErrorKind::Upstream,
                                "upstream_tool_call_dropped",
                                "upstream_error",
                                "upstream tool call is missing its function name",
                            ));
                        }
                        let arguments = if !tool.saw_arguments || tool.arguments.trim().is_empty() {
                            "{}".to_string()
                        } else {
                            if !serde_json::from_str::<Value>(&tool.arguments)
                                .is_ok_and(|value| value.is_object())
                            {
                                return Err(CompatError::new(
                                    ErrorKind::Upstream,
                                    "malformed_tool_call_arguments",
                                    "upstream_error",
                                    "upstream tool call arguments are not a JSON object",
                                ));
                            }
                            tool.arguments
                        };
                        let id = if tool.id.is_empty() {
                            let base = format!("call_{tool_index}");
                            crate::unique_identifier(&base, &mut used_call_ids)
                        } else {
                            tool.id
                        };
                        calls.push(json!({
                            "id": id,
                            "type": if tool.kind.is_empty() { "function" } else { tool.kind.as_str() },
                            "function": {"name": tool.name, "arguments": arguments}
                        }));
                    }
                    message["tool_calls"] = Value::Array(calls);
                    if choice.finish_reason.as_deref() != Some("length")
                        && choice.finish_reason.as_deref() != Some("content_filter")
                    {
                        choice.finish_reason = Some("tool_calls".to_string());
                    }
                } else if matches!(
                    choice.finish_reason.as_deref(),
                    Some("tool_calls" | "function_call")
                ) && choice.legacy_function_call.is_none()
                {
                    return Err(CompatError::new(
                        ErrorKind::IncompleteStream,
                        "incomplete_stream",
                        "upstream_error",
                        format!("choice {index} finished with tool_calls but sent no tool call"),
                    ));
                }
                if let Some(function_call) = choice.legacy_function_call {
                    if function_call.name.is_empty() {
                        return Err(CompatError::new(
                            ErrorKind::Upstream,
                            "upstream_tool_call_dropped",
                            "upstream_error",
                            "upstream function_call is missing its function name",
                        ));
                    }
                    let arguments =
                        if !function_call.saw_arguments || function_call.arguments.trim().is_empty() {
                            "{}".to_string()
                        } else {
                            if !serde_json::from_str::<Value>(&function_call.arguments)
                                .is_ok_and(|value| value.is_object())
                            {
                                return Err(CompatError::new(
                                    ErrorKind::Upstream,
                                    "malformed_tool_call_arguments",
                                    "upstream_error",
                                    "upstream function_call arguments are not a JSON object",
                                ));
                            }
                            function_call.arguments
                        };
                    message["function_call"] = json!({
                        "name": function_call.name,
                        "arguments": arguments
                    });
                }
                Ok(json!({"index": index, "message": message, "finish_reason": choice.finish_reason}))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut completion = json!({
            "id": self.id.unwrap_or_else(|| format!("chatcmpl_{}", now_millis())),
            "object": "chat.completion",
            "created": self.created.unwrap_or_else(now_seconds),
            "model": self.model.unwrap_or_else(|| requested_model.to_string()),
            "choices": choices
        });
        if let Some(fingerprint) = self.system_fingerprint {
            completion["system_fingerprint"] = fingerprint;
        }
        if let Some(usage) = self.usage {
            completion["usage"] = usage;
        }
        Ok(completion)
    }
}

fn limit_exceeded() -> CompatError {
    CompatError::new(
        ErrorKind::LimitExceeded,
        "upstream_server_error",
        "upstream_error",
        "aggregated upstream response exceeds configured limit",
    )
    .with_retryable(true)
}

fn normalized_chat_error(value: &Value) -> CompatError {
    let normalized = normalize_chat_error(Some(value));
    let mut error = CompatError::new(
        ErrorKind::Upstream,
        normalized
            .code
            .unwrap_or_else(|| "upstream_error".to_string()),
        normalized.error_type,
        normalized.message,
    );
    if let Some(param) = normalized.param {
        error = error.with_param(param);
    }
    error
}

fn aggregate_tool_key(
    calls: &BTreeMap<usize, AggregateToolCall>,
    next_key: &mut usize,
    tool: &Value,
) -> usize {
    let id = tool
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty());
    if let Some(id) = id {
        if let Some((key, _)) = calls.iter().find(|(_, state)| state.id == id) {
            return *key;
        }
    }
    if let Some(index) = tool.get("index").and_then(Value::as_u64) {
        let index = usize::try_from(index).unwrap_or(usize::MAX - 1);
        if let Some(state) = calls.get(&index) {
            if id.is_none() || state.id.is_empty() {
                return index;
            }
        } else {
            return index;
        }
    }
    let last_key = calls.keys().next_back().copied();
    if id.is_none() {
        return last_key.unwrap_or(0);
    }
    if let Some(key) = last_key.and_then(|key| key.checked_add(1)) {
        return key;
    }
    let key = *next_key;
    *next_key = next_key.saturating_add(1);
    while calls.contains_key(&key) {
        *next_key = next_key.saturating_add(1);
    }
    key
}

fn now_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn now_millis() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_millis())
}
