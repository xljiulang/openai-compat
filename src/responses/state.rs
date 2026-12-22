use super::{
    custom_tool_input, json, normalize_arguments, normalize_chat_error,
    normalize_tool_search_arguments, usage_to_responses, InlineThinkSplitter, ResponseCleaner,
    ToolCallKind, ToolShape, Value,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn clean_text<'a>(cleaner: Option<&ResponseCleaner>, text: &'a str) -> Cow<'a, str> {
    cleaner.map_or(Cow::Borrowed(text), |cleaner| {
        Cow::Owned(cleaner.as_ref()(text))
    })
}

#[derive(Clone)]
pub(super) struct TextTrack {
    id: String,
    index: usize,
    text: String,
}

#[derive(Clone)]
pub(super) struct CallTrack {
    item_id: String,
    call_id: String,
    display_name: String,
    namespace: Option<String>,
    custom: bool,
    tool_search: bool,
    arguments: String,
    emitted_arguments_len: usize,
    extra_content: Option<Value>,
    output_index: usize,
    added: bool,
}

#[derive(Debug, Clone)]
// Hot deltas stay typed until normalization; low-frequency protocol snapshots
// continue through the JSON path so the public event contract remains stable.
pub(super) enum RawEvent {
    ResponseStarted {
        response: Value,
    },
    Json {
        name: &'static str,
        data: Value,
    },
    ToolCallStarted {
        output_index: usize,
        item_id: String,
        raw_name: String,
        name: String,
        namespace: Option<String>,
        kind: ToolCallKind,
        call_id: String,
        extra_content: Option<Value>,
        item: Value,
    },
    TextDelta {
        item_id: String,
        output_index: usize,
        content_index: usize,
        delta: String,
    },
    ReasoningDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },
    RefusalDelta {
        item_id: String,
        output_index: usize,
        delta: String,
    },
    ToolCallArgumentsDelta {
        kind: ToolCallKind,
        item_id: String,
        output_index: usize,
        delta: String,
    },
    Completed {
        response: Value,
    },
    Incomplete {
        response: Value,
        reason: String,
    },
    Failed {
        response: Value,
        error: crate::CompatError,
    },
}

/// Stateful Chat chunk translator used by the public event normalizer.
pub(super) struct StateMachine {
    response_id: String,
    model: String,
    created_at: u64,
    service_tier: Option<Value>,
    system_fingerprint: Option<Value>,
    shape: ToolShape,
    created: bool,
    next_index: usize,
    reasoning: Option<TextTrack>,
    reasoning_pending: String,
    text: Option<TextTrack>,
    text_pending: String,
    refusal: Option<TextTrack>,
    inline_think: InlineThinkSplitter,
    calls: BTreeMap<usize, CallTrack>,
    completed_call_ids: std::collections::HashSet<String>,
    next_call_key_to_add: usize,
    output: Vec<Value>,
    finish_reason: Option<String>,
    usage: Option<Value>,
    choice_index: Option<usize>,
    failure: Option<crate::CompatError>,
    finished: bool,
    cleaner: Option<ResponseCleaner>,
    max_bytes: usize,
    bytes_received: usize,
}

fn upstream_error(code: impl Into<String>, message: impl Into<String>) -> crate::CompatError {
    crate::CompatError::new(crate::ErrorKind::Upstream, code, "upstream_error", message)
}

fn compat_error_from_chat_info(info: super::ChatErrorInfo) -> crate::CompatError {
    let mut error = crate::CompatError::new(
        crate::ErrorKind::Upstream,
        info.code.unwrap_or_else(|| "upstream_error".to_string()),
        info.error_type,
        info.message,
    );
    if let Some(param) = info.param {
        error = error.with_param(param);
    }
    error
}

impl StateMachine {
    pub(super) fn new(
        response_id: String,
        model: String,
        shape: ToolShape,
        cleaner: Option<ResponseCleaner>,
    ) -> Self {
        Self {
            response_id,
            model,
            created_at: unix_now(),
            service_tier: None,
            system_fingerprint: None,
            shape,
            created: false,
            next_index: 0,
            reasoning: None,
            reasoning_pending: String::new(),
            text: None,
            text_pending: String::new(),
            refusal: None,
            inline_think: InlineThinkSplitter::default(),
            calls: BTreeMap::new(),
            completed_call_ids: std::collections::HashSet::new(),
            next_call_key_to_add: 0,
            output: Vec::new(),
            finish_reason: None,
            usage: None,
            choice_index: None,
            failure: None,
            finished: false,
            cleaner,
            max_bytes: crate::DEFAULT_MAX_RESPONSE_BYTES,
            bytes_received: 0,
        }
    }

    /// Caps how much translated output the stream keeps in memory.
    ///
    /// The cap covers text, its pending leading whitespace, reasoning and its
    /// pending buffer, refusal text, tool-call metadata and `extra_content`
    /// retained while the response streams. Once it is breached the response
    /// fails with `response_too_large`, because a streaming translation cannot
    /// report the output it refused to hold. A cap of `0` rejects any retained
    /// output. It composes with any constructor, for example
    /// `ResponsesStream::with_shape(..).with_max_bytes(1024 * 1024)`.
    #[must_use]
    pub(super) fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Translates one Chat completion chunk into zero or more Responses SSE events.
    // A chunk is decoded in a fixed order so metadata, refusal, text, tool calls
    // and completion markers remain visible in one state-machine pass.
    #[allow(clippy::too_many_lines)]
    pub(super) fn push(&mut self, chunk: &Value) -> Vec<RawEvent> {
        if self.finished {
            return Vec::new();
        }
        if let Some(id) = chunk
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
        {
            self.response_id = if id.starts_with("resp_") {
                id.to_string()
            } else {
                format!("resp_{}", id.strip_prefix("chatcmpl-").unwrap_or(id))
            };
        }
        if let Some(model) = chunk
            .get("model")
            .and_then(Value::as_str)
            .filter(|model| !model.is_empty())
        {
            self.model = model.to_string();
        }
        if let Some(created) = chunk.get("created").and_then(Value::as_u64) {
            self.created_at = created;
        }
        if let Some(service_tier) = chunk.get("service_tier").filter(|value| !value.is_null()) {
            self.service_tier = Some(service_tier.clone());
        }
        if let Some(fingerprint) = chunk
            .get("system_fingerprint")
            .filter(|value| !value.is_null())
        {
            self.system_fingerprint = Some(fingerprint.clone());
        }
        let mut events = self.ensure_created();
        if let Some(error) = chunk.get("error").filter(|value| !value.is_null()) {
            let error = normalize_chat_error(Some(error));
            self.failure = Some(compat_error_from_chat_info(error));
            events.extend(self.finish());
            return events;
        }
        if let Some(usage) = chunk.get("usage").filter(|value| !value.is_null()) {
            self.usage = Some(usage.clone());
        }
        let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
            return events;
        };
        if choices.len() > 1 {
            self.failure = Some(upstream_error(
                "multiple_choices_unsupported",
                "upstream returned multiple choices for a single Responses translation",
            ));
            events.extend(self.finish());
            return events;
        }
        for choice in choices {
            let choice_index = choice
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|index| usize::try_from(index).ok())
                .unwrap_or(0);
            if let Some(previous) = self.choice_index {
                if previous != choice_index {
                    self.failure = Some(upstream_error(
                        "multiple_choices_unsupported",
                        "upstream changed choice index for a single Responses translation",
                    ));
                    events.extend(self.finish());
                    return events;
                }
            } else {
                self.choice_index = Some(choice_index);
            }
            let delta = choice.get("delta").unwrap_or(&Value::Null);
            if let Some(reasoning) = self.reasoning_fragment(delta) {
                events.extend(self.reasoning_text_fragment(&reasoning));
                if self.exceeded_limit() {
                    events.extend(self.finish());
                    return events;
                }
            }
            if let Some(content) = delta.get("content").and_then(Value::as_str) {
                if !content.is_empty() {
                    events.extend(self.inline_content_delta(content));
                    if self.exceeded_limit() {
                        events.extend(self.finish());
                        return events;
                    }
                }
            }
            if let Some(refusal) = delta.get("refusal").and_then(Value::as_str) {
                if !refusal.is_empty() {
                    events.extend(self.refusal_delta(refusal));
                    if self.exceeded_limit() {
                        events.extend(self.finish());
                        return events;
                    }
                }
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                events.extend(self.flush_inline_think());
                self.text_pending.clear();
                for call in calls {
                    events.extend(self.tool_delta(call));
                    if self.exceeded_limit() {
                        events.extend(self.finish());
                        return events;
                    }
                }
            }
            if let Some(function_call) = delta
                .get("function_call")
                .filter(|value| crate::has_legacy_function_call(value))
            {
                events.extend(self.flush_inline_think());
                self.text_pending.clear();
                let mut call = serde_json::Map::new();
                if let Some(id) = function_call.get("id") {
                    call.insert("id".to_string(), id.clone());
                }
                call.insert("function".to_string(), function_call.clone());
                events.extend(self.tool_delta(&Value::Object(call)));
                if self.exceeded_limit() {
                    events.extend(self.finish());
                    return events;
                }
            }
            if self.finish_reason.is_none() {
                if let Some(reason) = choice
                    .get("finish_reason")
                    .and_then(Value::as_str)
                    .filter(|reason| !reason.is_empty() && *reason != "null")
                {
                    self.finish_reason = Some(reason.to_string());
                }
            }
            if matches!(
                choice.get("finish_reason").and_then(Value::as_str),
                Some("tool_calls" | "function_call")
            ) {
                events.extend(self.flush_ready_calls());
                events.extend(self.reasoning_done());
                events.extend(self.finish_text());
                events.extend(self.refusal_done());
                events.extend(self.finish_added_calls());
            }
        }
        events
    }

    /// Emits terminal events exactly once.
    ///
    /// # Panics
    ///
    /// Panics only if an internal call key disappears between lookups, which
    /// cannot happen because the key came from the same map.
    // The terminal path must emit reasoning, text and tool-call closures in a
    // fixed order before the final event, which makes it one linear sequence.
    #[allow(clippy::too_many_lines)]
    pub(super) fn finish(&mut self) -> Vec<RawEvent> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut events = self.ensure_created();
        events.extend(self.flush_inline_think());
        events.extend(self.reasoning_done());
        self.reasoning_pending.clear();
        events.extend(self.finish_text());
        events.extend(self.refusal_done());
        events.extend(self.flush_ready_calls());
        for key in self.calls.keys().copied().collect::<Vec<_>>() {
            let (added, missing_name) = self.calls.get(&key).map_or((true, true), |call| {
                (call.added, call.display_name.is_empty())
            });
            if added || missing_name {
                continue;
            }
            if self.calls[&key].call_id.is_empty() {
                self.calls
                    .get_mut(&key)
                    .expect("call key came from self.calls")
                    .call_id = format!("call_{key}");
            }
            events.extend(self.add_call_events(key));
        }

        let missing_finish = self.finish_reason.is_none();
        if self.failure.is_none()
            && missing_finish
            && self.output.is_empty()
            && self.calls.is_empty()
        {
            self.failure = Some(upstream_error(
                "incomplete_stream",
                "upstream stream ended without output or finish_reason",
            ));
        }
        let incomplete_reason = match self.finish_reason.as_deref() {
            Some("length") => Some("max_output_tokens"),
            Some("content_filter" | "sensitive") => Some("content_filter"),
            None if self.failure.is_none() => Some("max_output_tokens"),
            _ => None,
        };
        if self.failure.is_none() && incomplete_reason.is_none() {
            for call in self.calls.values() {
                if call.display_name.is_empty() {
                    self.failure = Some(upstream_error(
                        "upstream_tool_call_dropped",
                        "upstream returned a tool call without a function name",
                    ));
                    break;
                }
                if !call.custom && !call.tool_search && normalize_arguments(&call.arguments).1 {
                    self.failure = Some(upstream_error(
                        "malformed_tool_call_arguments",
                        format!("tool call arguments for {} are invalid", call.display_name),
                    ));
                    break;
                }
            }
        }
        if self.failure.is_none() {
            let calls = std::mem::take(&mut self.calls);
            events.extend(self.finish_calls(calls.into_values()));
        }
        let terminal = if let Some(failure) = self.failure.take() {
            let response = json!({
                "id": self.response_id,
                "object": "response",
                "created_at": self.created_at,
                "status": "failed",
                "model": self.model,
                "service_tier": self.service_tier,
                "system_fingerprint": self.system_fingerprint,
                "output": self.output,
                "error": null
            });
            RawEvent::Failed {
                response,
                error: failure,
            }
        } else if let Some(reason) = incomplete_reason {
            let reason = reason.to_string();
            RawEvent::Incomplete {
                response: json!({
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "incomplete",
                    "model": self.model,
                    "service_tier": self.service_tier,
                    "system_fingerprint": self.system_fingerprint,
                    "output": self.output,
                    "error": null,
                    "incomplete_details": { "reason": reason.clone() },
                    "usage": usage_to_responses(self.usage.as_ref())
                }),
                reason,
            }
        } else {
            RawEvent::Completed {
                response: json!({
                    "id": self.response_id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "completed",
                    "model": self.model,
                    "service_tier": self.service_tier,
                    "system_fingerprint": self.system_fingerprint,
                    "output": self.output,
                    "error": null,
                    "usage": usage_to_responses(self.usage.as_ref())
                }),
            }
        };
        events.push(terminal);
        events
    }

    /// Marks the stream as failed and emits its terminal event.
    pub(super) fn fail(
        &mut self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Vec<RawEvent> {
        if self.finished {
            return Vec::new();
        }
        self.failure = Some(upstream_error(code, message));
        self.finish()
    }

    /// Counts retained output bytes against the configured limit.
    fn account(&mut self, bytes: usize) {
        self.bytes_received = self.bytes_received.saturating_add(bytes);
    }

    /// Turns a breached limit into a terminal failure and reports it.
    ///
    /// The translator holds the whole output so it can emit `*.done` events and
    /// the final Responses object. Once that is over budget the response cannot
    /// be completed faithfully, so it fails instead of truncating.
    fn exceeded_limit(&mut self) -> bool {
        if self.bytes_received <= self.max_bytes {
            return false;
        }
        if self.failure.is_none() {
            self.failure = Some(upstream_error(
                "response_too_large",
                "translated upstream stream exceeds the configured limit",
            ));
        }
        true
    }

    fn ensure_created(&mut self) -> Vec<RawEvent> {
        if self.created {
            return Vec::new();
        }
        self.created = true;
        let response = json!({
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": "in_progress",
            "model": self.model,
            "service_tier": self.service_tier,
            "system_fingerprint": self.system_fingerprint,
            "output": [],
            "error": null
        });
        vec![RawEvent::ResponseStarted { response }]
    }

    fn inline_content_delta(&mut self, delta: &str) -> Vec<RawEvent> {
        let (thinking, text) = self.inline_think.push(delta);
        self.emit_inline_think_parts(thinking, text)
    }

    fn flush_inline_think(&mut self) -> Vec<RawEvent> {
        let (thinking, text) = self.inline_think.flush();
        self.emit_inline_think_parts(thinking, text)
    }

    fn emit_inline_think_parts(
        &mut self,
        thinking: Option<String>,
        text: Option<String>,
    ) -> Vec<RawEvent> {
        let mut events = Vec::new();
        if let Some(thinking) = thinking {
            events.extend(self.reasoning_delta(&thinking));
        }
        if let Some(text) = text {
            events.extend(self.text_delta(&text));
        }
        events
    }

    fn reasoning_start(&mut self) -> Vec<RawEvent> {
        if self.reasoning.is_some() {
            return Vec::new();
        }
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let id = gen_id("rs");
        self.reasoning = Some(TextTrack {
            id: id.clone(),
            index,
            text: String::new(),
        });
        vec![
            sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": { "id": id, "type": "reasoning", "summary": [] }
                }),
            ),
            sse_event(
                "response.reasoning_summary_part.added",
                json!({
                    "type": "response.reasoning_summary_part.added",
                    "item_id": id,
                    "output_index": index,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": "" }
                }),
            ),
        ]
    }

    fn reasoning_done(&mut self) -> Vec<RawEvent> {
        let Some(track) = self.reasoning.take() else {
            return Vec::new();
        };
        self.reasoning_pending.clear();
        let item = json!({
            "id": track.id,
            "type": "reasoning",
            "summary": [{ "type": "summary_text", "text": track.text }]
        });
        let terminal = sse_output_item_done(track.index, &item);
        self.output.push(item);
        vec![
            sse_event(
                "response.reasoning_summary_text.done",
                json!({
                    "type": "response.reasoning_summary_text.done",
                    "item_id": track.id,
                    "output_index": track.index,
                    "summary_index": 0,
                    "text": track.text
                }),
            ),
            sse_event(
                "response.reasoning_summary_part.done",
                json!({
                    "type": "response.reasoning_summary_part.done",
                    "item_id": track.id,
                    "output_index": track.index,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": track.text }
                }),
            ),
            terminal,
        ]
    }

    fn reasoning_delta(&mut self, delta: &str) -> Vec<RawEvent> {
        self.account(delta.len());
        if self.exceeded_limit() {
            return Vec::new();
        }
        self.reasoning_delta_unaccounted(delta)
    }

    fn reasoning_delta_unaccounted(&mut self, delta: &str) -> Vec<RawEvent> {
        let mut events = self.reasoning_start();
        let track = self
            .reasoning
            .as_mut()
            .expect("reasoning_start must create a track");
        track.text.push_str(delta);
        events.push(RawEvent::ReasoningDelta {
            item_id: track.id.clone(),
            output_index: track.index,
            delta: delta.to_string(),
        });
        events
    }

    fn reasoning_text_fragment(&mut self, delta: &str) -> Vec<RawEvent> {
        let mut events = Vec::new();
        if self.reasoning.is_none() {
            self.account(delta.len());
            if self.exceeded_limit() {
                return events;
            }
            self.reasoning_pending.push_str(delta);
            if self.reasoning_pending.trim().is_empty() {
                return events;
            }
            let pending = std::mem::take(&mut self.reasoning_pending);
            events.extend(self.reasoning_delta_owned(pending));
        } else {
            events.extend(self.reasoning_delta(delta));
        }
        events
    }

    fn reasoning_delta_owned(&mut self, delta: String) -> Vec<RawEvent> {
        let mut events = self.reasoning_start();
        let track = self
            .reasoning
            .as_mut()
            .expect("reasoning_start must create a track");
        let event_delta = delta.clone();
        track.text = delta;
        events.push(RawEvent::ReasoningDelta {
            item_id: track.id.clone(),
            output_index: track.index,
            delta: event_delta,
        });
        events
    }

    fn reasoning_fragment(&self, delta: &Value) -> Option<String> {
        if self.reasoning.is_some() {
            return raw_reasoning_text(delta).or_else(|| raw_reasoning_whitespace(delta));
        }
        raw_reasoning_text(delta).or_else(|| raw_reasoning_whitespace(delta))
    }

    fn text_delta(&mut self, delta: &str) -> Vec<RawEvent> {
        let cleaned = clean_text(self.cleaner.as_ref(), delta);
        if cleaned.is_empty() {
            return Vec::new();
        }
        let delta = cleaned.as_ref();
        self.account(delta.len());
        if self.exceeded_limit() {
            return Vec::new();
        }
        if self.text.is_none() {
            self.text_pending.push_str(delta);
            if self.text_pending.trim().is_empty() {
                return Vec::new();
            }
            let pending = std::mem::take(&mut self.text_pending);
            return self.text_delta_owned(pending);
        }
        self.text_delta_unaccounted(delta)
    }

    fn text_delta_owned(&mut self, delta: String) -> Vec<RawEvent> {
        let mut events = Vec::new();
        if self.text.is_none() {
            let index = self.next_index;
            self.next_index += 1;
            let id = gen_id("msg");
            let event_delta = delta.clone();
            self.text = Some(TextTrack {
                id: id.clone(),
                index,
                text: delta,
            });
            events.push(sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                }),
            ));
            events.push(sse_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": id,
                    "output_index": index,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "", "annotations": [] }
                }),
            ));
            events.push(RawEvent::TextDelta {
                item_id: id,
                output_index: index,
                content_index: 0,
                delta: event_delta,
            });
            return events;
        }
        self.text_delta_unaccounted(&delta)
    }

    fn text_delta_unaccounted(&mut self, delta: &str) -> Vec<RawEvent> {
        let mut events = Vec::new();
        if self.text.is_none() {
            let index = self.next_index;
            self.next_index += 1;
            let id = gen_id("msg");
            self.text = Some(TextTrack {
                id: id.clone(),
                index,
                text: String::new(),
            });
            events.push(sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                }),
            ));
            events.push(sse_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": id,
                    "output_index": index,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "", "annotations": [] }
                }),
            ));
        }
        let track = self.text.as_mut().unwrap();
        track.text.push_str(delta);
        events.push(RawEvent::TextDelta {
            item_id: track.id.clone(),
            output_index: track.index,
            content_index: 0,
            delta: delta.to_string(),
        });
        events
    }

    fn refusal_start(&mut self) -> Vec<RawEvent> {
        if self.refusal.is_some() {
            return Vec::new();
        }
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let id = gen_id("msg");
        self.refusal = Some(TextTrack {
            id: id.clone(),
            index,
            text: String::new(),
        });
        vec![
            sse_event(
                "response.output_item.added",
                json!({
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                }),
            ),
            sse_event(
                "response.content_part.added",
                json!({
                    "type": "response.content_part.added",
                    "item_id": id,
                    "output_index": index,
                    "content_index": 0,
                    "part": { "type": "refusal", "refusal": "" }
                }),
            ),
        ]
    }

    fn refusal_delta(&mut self, delta: &str) -> Vec<RawEvent> {
        self.account(delta.len());
        if self.exceeded_limit() {
            return Vec::new();
        }
        let mut events = self.refusal_start();
        let track = self
            .refusal
            .as_mut()
            .expect("refusal_start must create a track");
        track.text.push_str(delta);
        events.push(RawEvent::RefusalDelta {
            item_id: track.id.clone(),
            output_index: track.index,
            delta: delta.to_string(),
        });
        events
    }

    fn refusal_done(&mut self) -> Vec<RawEvent> {
        let Some(track) = self.refusal.take() else {
            return Vec::new();
        };
        let item = json!({
            "id": track.id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "refusal",
                "refusal": track.text
            }]
        });
        let terminal = sse_output_item_done(track.index, &item);
        self.output.push(item);
        vec![
            sse_event(
                "response.refusal.done",
                json!({
                    "type": "response.refusal.done",
                    "item_id": track.id,
                    "output_index": track.index,
                    "content_index": 0,
                    "refusal": track.text
                }),
            ),
            sse_event(
                "response.content_part.done",
                json!({
                    "type": "response.content_part.done",
                    "item_id": track.id,
                    "output_index": track.index,
                    "content_index": 0,
                    "part": {
                        "type": "refusal",
                        "refusal": track.text
                    }
                }),
            ),
            terminal,
        ]
    }

    fn resolve_tool_key(&self, call: &Value) -> usize {
        let call_id = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let call_name = call
            .pointer("/function/name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty());
        if let Some(call_id) = call_id {
            if let Some((key, _)) = self
                .calls
                .iter()
                .find(|(_, state)| state.call_id == call_id)
            {
                return *key;
            }
        }
        if let Some(index) = call.get("index").and_then(Value::as_u64) {
            return usize::try_from(index).unwrap_or(usize::MAX - 1);
        }

        let last_key = self.calls.keys().next_back().copied();
        if call_id.is_none() {
            return last_key.unwrap_or(0);
        }
        if let Some(last_key) = last_key {
            if let Some(last) = self.calls.get(&last_key) {
                if last.call_id.is_empty()
                    && call_name.is_none_or(|name| {
                        last.display_name.is_empty() || last.display_name == name
                    })
                {
                    return last_key;
                }
            }
        }
        match last_key {
            Some(key) => key.checked_add(1).unwrap_or(key),
            None => 0,
        }
    }

    // Each branch closes one tool-call kind and shares the completion bookkeeping,
    // so the branches stay side by side for parity.
    #[allow(clippy::too_many_lines)]
    fn finish_calls(&mut self, calls: impl IntoIterator<Item = CallTrack>) -> Vec<RawEvent> {
        let mut events = Vec::new();
        for call in calls {
            if !call.call_id.is_empty() && !self.completed_call_ids.insert(call.call_id.clone()) {
                continue;
            }
            if call.custom {
                let input = custom_tool_input(&call.arguments);
                if !input.is_empty() {
                    events.push(RawEvent::ToolCallArgumentsDelta {
                        kind: ToolCallKind::Custom,
                        item_id: call.item_id.clone(),
                        output_index: call.output_index,
                        delta: input.clone(),
                    });
                }
                events.push(sse_event(
                    "response.custom_tool_call_input.done",
                    json!({
                        "type": "response.custom_tool_call_input.done",
                        "item_id": call.item_id,
                        "output_index": call.output_index,
                        "input": input
                    }),
                ));
                let item = json!({
                    "id": call.item_id,
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "name": call.display_name,
                    "input": input
                });
                let terminal = sse_output_item_done(call.output_index, &item);
                self.output.push(item);
                events.push(terminal);
            } else if call.tool_search {
                let arguments = normalize_tool_search_arguments(&call.arguments);
                let item = json!({
                    "id": call.item_id,
                    "type": "tool_search_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "execution": "client",
                    "arguments": arguments
                });
                let terminal = sse_output_item_done(call.output_index, &item);
                self.output.push(item);
                events.push(terminal);
            } else {
                let arguments = if call.arguments.trim().is_empty() {
                    "{}".to_string()
                } else {
                    call.arguments.clone()
                };
                if call.emitted_arguments_len == 0 && call.arguments.trim().is_empty() {
                    events.push(RawEvent::ToolCallArgumentsDelta {
                        kind: ToolCallKind::Function,
                        item_id: call.item_id.clone(),
                        output_index: call.output_index,
                        delta: "{}".to_string(),
                    });
                } else if call.emitted_arguments_len < call.arguments.len() {
                    events.push(RawEvent::ToolCallArgumentsDelta {
                        kind: ToolCallKind::Function,
                        item_id: call.item_id.clone(),
                        output_index: call.output_index,
                        delta: call.arguments[call.emitted_arguments_len..].to_string(),
                    });
                }
                events.push(sse_event(
                    "response.function_call_arguments.done",
                    json!({
                        "type": "response.function_call_arguments.done",
                        "item_id": call.item_id,
                        "output_index": call.output_index,
                        "arguments": arguments
                    }),
                ));
                let mut item = json!({
                    "id": call.item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "name": call.display_name,
                    "arguments": arguments
                });
                if let Some(namespace) = call.namespace {
                    item["namespace"] = json!(namespace);
                }
                if let Some(extra_content) = call.extra_content {
                    item["extra_content"] = extra_content;
                }
                let terminal = sse_output_item_done(call.output_index, &item);
                self.output.push(item);
                events.push(terminal);
            }
        }
        events
    }

    fn finish_text(&mut self) -> Vec<RawEvent> {
        self.text_pending.clear();
        let Some(track) = self.text.take() else {
            return Vec::new();
        };
        let item = json!({
            "id": track.id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{
                "type": "output_text",
                "text": track.text,
                "annotations": []
            }]
        });
        let terminal = sse_output_item_done(track.index, &item);
        self.output.push(item);
        vec![
            sse_event(
                "response.output_text.done",
                json!({
                    "type": "response.output_text.done",
                    "item_id": track.id,
                    "output_index": track.index,
                    "content_index": 0,
                    "text": track.text,
                    "annotations": []
                }),
            ),
            sse_event(
                "response.content_part.done",
                json!({
                    "type": "response.content_part.done",
                    "item_id": track.id,
                    "output_index": track.index,
                    "content_index": 0,
                    "part": {
                        "type": "output_text",
                        "text": track.text,
                        "annotations": []
                    }
                }),
            ),
            terminal,
        ]
    }

    fn finish_added_calls(&mut self) -> Vec<RawEvent> {
        let keys = self
            .calls
            .iter()
            .filter_map(|(key, call)| {
                (call.added
                    && !call.display_name.is_empty()
                    && (call.custom || call.tool_search || !normalize_arguments(&call.arguments).1))
                    .then_some(*key)
            })
            .collect::<Vec<_>>();
        let mut events = Vec::new();
        for key in keys {
            let Some(call) = self.calls.remove(&key) else {
                continue;
            };
            events.extend(self.finish_calls(std::iter::once(call)));
        }
        events
    }

    fn flush_ready_calls(&mut self) -> Vec<RawEvent> {
        let mut events = Vec::new();
        loop {
            let key = self.next_call_key_to_add;
            let Some(state) = self.calls.get(&key) else {
                break;
            };
            if state.added {
                self.next_call_key_to_add = self.next_call_key_to_add.saturating_add(1);
                continue;
            }
            if state.call_id.is_empty() || state.display_name.is_empty() {
                break;
            }
            events.extend(self.add_call_events(key));
            self.next_call_key_to_add = self.next_call_key_to_add.saturating_add(1);
        }
        events
    }

    fn add_call_events(&mut self, key: usize) -> Vec<RawEvent> {
        let Some(state) = self.calls.get(&key) else {
            return Vec::new();
        };
        if state.added || state.call_id.is_empty() || state.display_name.is_empty() {
            return Vec::new();
        }

        let raw_name = state.display_name.clone();
        let call_id = state.call_id.clone();
        let arguments = state.arguments.clone();
        let extra_content = state.extra_content.clone();
        let (display_name, namespace) = self.shape.resolve(&raw_name);
        let custom = self.shape.is_custom(&display_name);
        let tool_search = self.shape.is_tool_search(&display_name);
        let kind = if custom {
            ToolCallKind::Custom
        } else if tool_search {
            ToolCallKind::ToolSearch
        } else {
            ToolCallKind::Function
        };
        let output_index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let item_id = gen_id(if custom {
            "ctc"
        } else if tool_search {
            "tsc"
        } else {
            "fc"
        });

        let Some(state) = self.calls.get_mut(&key) else {
            return Vec::new();
        };
        state.added = true;
        state.display_name.clone_from(&display_name);
        state.namespace.clone_from(&namespace);
        state.custom = custom;
        state.tool_search = tool_search;
        state.output_index = output_index;
        state.item_id.clone_from(&item_id);

        let item = if custom {
            json!({
                "id": item_id,
                "type": "custom_tool_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": display_name,
                "input": ""
            })
        } else if tool_search {
            json!({
                "id": item_id,
                "type": "tool_search_call",
                "status": "in_progress",
                "call_id": call_id,
                "execution": "client",
                "arguments": {}
            })
        } else {
            let mut item = json!({
                "id": item_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": display_name,
                "arguments": ""
            });
            if let Some(ref namespace) = namespace {
                item["namespace"] = json!(namespace);
            }
            if let Some(ref extra_content) = extra_content {
                item["extra_content"] = extra_content.clone();
            }
            item
        };

        let mut events = vec![RawEvent::ToolCallStarted {
            output_index,
            item_id: item_id.clone(),
            raw_name,
            name: display_name.clone(),
            namespace: namespace.clone(),
            kind,
            call_id: call_id.clone(),
            extra_content: extra_content.clone(),
            item,
        }];
        if !custom && !arguments.trim().is_empty() {
            events.push(RawEvent::ToolCallArgumentsDelta {
                kind,
                item_id: item_id.clone(),
                output_index,
                delta: arguments,
            });
            state.emitted_arguments_len = state.arguments.len();
        }
        events
    }

    fn tool_delta(&mut self, call: &Value) -> Vec<RawEvent> {
        let tool_index = self.resolve_tool_key(call);
        let mut events = Vec::new();
        let was_added = self.calls.get(&tool_index).is_some_and(|track| track.added);
        let arguments = call
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("");
        let metadata_bytes = call
            .get("id")
            .and_then(Value::as_str)
            .map_or(0, str::len)
            .saturating_add(
                call.pointer("/function/name")
                    .and_then(Value::as_str)
                    .map_or(0, str::len),
            )
            .saturating_add(
                call.get("extra_content")
                    .and_then(|value| serde_json::to_vec(value).ok())
                    .map_or(0, |value| value.len()),
            );
        self.account(arguments.len().saturating_add(metadata_bytes));
        if self.exceeded_limit() {
            return events;
        }
        let state = self.calls.entry(tool_index).or_insert_with(|| CallTrack {
            item_id: String::new(),
            call_id: String::new(),
            display_name: String::new(),
            namespace: None,
            custom: false,
            tool_search: false,
            arguments: String::new(),
            emitted_arguments_len: 0,
            extra_content: None,
            output_index: 0,
            added: false,
        });
        if !state.added {
            if let Some(call_id) = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|call_id| !call_id.is_empty())
            {
                state.call_id = call_id.to_string();
            }
            if let Some(name) = call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
            {
                state.display_name = name.to_string();
            }
        }
        if let Some(extra) = call
            .get("extra_content")
            .filter(|value| value.as_object().is_some_and(|extra| !extra.is_empty()))
        {
            state.extra_content = Some(extra.clone());
        }
        state.arguments.push_str(arguments);
        let kind = if state.custom {
            ToolCallKind::Custom
        } else if state.tool_search {
            ToolCallKind::ToolSearch
        } else {
            ToolCallKind::Function
        };
        let existing = was_added.then(|| (state.item_id.clone(), state.output_index, kind));

        events.extend(self.flush_ready_calls());
        if let Some((item_id, output_index, kind)) = existing {
            if kind == ToolCallKind::Custom {
                return events;
            }
            let state = self
                .calls
                .get_mut(&tool_index)
                .expect("added tool call state must remain available");
            let pending = &state.arguments[state.emitted_arguments_len..];
            if !pending.is_empty() {
                events.push(RawEvent::ToolCallArgumentsDelta {
                    kind,
                    item_id,
                    output_index,
                    delta: pending.to_string(),
                });
                state.emitted_arguments_len = state.arguments.len();
            }
        }
        events
    }
}

/// Extracts reasoning text from a Chat delta or message.
///
/// Upstreams disagree on the field: `reasoning_content` (`DeepSeek`, `Kimi`),
/// `reasoning` (`OpenRouter`) or `reasoning_details[].text` (aggregated
/// providers). Both the streaming translator and the non-streaming aggregator
/// use this so the two paths cannot drift apart.
pub fn reasoning_text(delta: &Value) -> Option<String> {
    delta
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(str::to_string)
        .or_else(|| {
            delta
                .get("reasoning")
                .and_then(Value::as_str)
                .filter(|text| !text.trim().is_empty())
                .map(str::to_string)
        })
        .or_else(|| {
            let reasoning = delta.get("reasoning")?;
            for key in ["content", "text", "summary"] {
                if let Some(text) = reasoning
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|text| !text.trim().is_empty())
                {
                    return Some(text.to_string());
                }
            }
            None
        })
        .or_else(|| {
            let details = delta.get("reasoning_details")?;
            let parts = match details {
                Value::Array(parts) => parts.iter().collect::<Vec<_>>(),
                other => vec![other],
            };
            let text = parts
                .into_iter()
                .filter_map(reasoning_detail_text)
                .filter(|text| !text.trim().is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            (!text.trim().is_empty()).then_some(text)
        })
}

fn raw_reasoning_text(delta: &Value) -> Option<String> {
    reasoning_text(delta)
}

fn raw_reasoning_whitespace(delta: &Value) -> Option<String> {
    delta
        .get("reasoning_content")
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            delta
                .get("reasoning")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
}

fn reasoning_detail_text(detail: &Value) -> Option<String> {
    for key in ["text", "content", "summary"] {
        if let Some(text) = detail
            .get(key)
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
        {
            return Some(text.to_string());
        }
    }
    if let Some(parts) = detail.get("parts").and_then(Value::as_array) {
        let text = parts
            .iter()
            .filter_map(reasoning_detail_text)
            .collect::<Vec<_>>()
            .join("\n\n");
        return (!text.trim().is_empty()).then_some(text);
    }
    None
}

// Keeping the event name and JSON payload together lets the normalizer map
// state transitions directly to semantic events without an SSE byte roundtrip.
#[allow(clippy::needless_pass_by_value)]
pub(super) fn sse_event(name: &'static str, data: Value) -> RawEvent {
    RawEvent::Json { name, data }
}

pub(super) fn sse_output_item_done(output_index: usize, item: &Value) -> RawEvent {
    sse_event(
        "response.output_item.done",
        json!({
            "type": "response.output_item.done",
            "output_index": output_index,
            "item": item
        }),
    )
}

pub(super) fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

pub(super) fn gen_id(prefix: &str) -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    format!(
        "{prefix}_{}_{}",
        unix_now(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    )
}
