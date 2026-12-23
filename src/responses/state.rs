mod message;
mod response;
mod tool;

use super::{json, InlineThinkSplitter, ResponseCleaner, ToolShape, TranslationEvent, Value};
use crate::error::{normalize_chat_error, ChatErrorInfo, CompatError, ErrorKind};
use crate::reasoning::ReasoningState;
use message::{MessageTrack, TextTrack};
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tool::CallTrack;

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
    reasoning_state: Option<ReasoningState>,
    message: Option<MessageTrack>,
    text_pending: String,
    inline_think: InlineThinkSplitter,
    calls: BTreeMap<usize, CallTrack>,
    completed_call_ids: HashSet<String>,
    next_call_key_to_add: usize,
    output: BTreeMap<usize, Value>,
    finish_reason: Option<String>,
    output_finished: bool,
    usage: Option<Value>,
    choice_index: Option<usize>,
    failure: Option<CompatError>,
    finished: bool,
    cleaner: Option<ResponseCleaner>,
    max_bytes: usize,
    bytes_received: usize,
}

fn upstream_error(code: impl Into<String>, message: impl Into<String>) -> CompatError {
    CompatError::new(ErrorKind::Upstream, code, "upstream_error", message)
}

fn compat_error_from_chat_info(info: ChatErrorInfo) -> CompatError {
    let mut error = CompatError::new(
        ErrorKind::Upstream,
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
            reasoning_state: None,
            message: None,
            text_pending: String::new(),
            inline_think: InlineThinkSplitter::default(),
            calls: BTreeMap::new(),
            completed_call_ids: HashSet::new(),
            next_call_key_to_add: 0,
            output: BTreeMap::new(),
            finish_reason: None,
            output_finished: false,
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
    /// pending buffer, raw content held by the inline-think splitter, refusal
    /// text, tool-call metadata and `extra_content` retained while the response
    /// streams. Once it is breached the response fails with `response_too_large`,
    /// because a streaming translation cannot report the output it refused to
    /// hold. A cap of `0` rejects any retained output. It composes with any
    /// constructor, for example
    /// `ResponsesStream::with_shape(..).with_max_bytes(1024 * 1024)`.
    #[must_use]
    pub(super) fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = max_bytes;
        self
    }

    /// Translates one Chat completion chunk into semantic translation events.
    // A chunk is decoded in a fixed order so metadata, refusal, text, tool calls
    // and completion markers remain visible in one state-machine pass.
    #[allow(clippy::too_many_lines)]
    pub(super) fn push(&mut self, chunk: &Value) -> Vec<TranslationEvent> {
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
        if self.output_finished {
            return events;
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
            events.extend(self.capture_reasoning_state(delta));
            if self.exceeded_limit() {
                events.extend(self.finish());
                return events;
            }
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
                    self.output_finished = true;
                }
            }
            if matches!(
                choice.get("finish_reason").and_then(Value::as_str),
                Some("tool_calls" | "function_call")
            ) {
                events.extend(self.flush_ready_calls());
                events.extend(self.reasoning_done());
                events.extend(self.finish_message());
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
    pub(super) fn finish(&mut self) -> Vec<TranslationEvent> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let mut events = self.ensure_created();
        events.extend(self.flush_inline_think());
        events.extend(self.reasoning_done());
        self.reasoning_pending.clear();
        events.extend(self.finish_message());
        events.extend(self.flush_ready_calls());
        let mut used_call_ids = self.completed_call_ids.clone();
        used_call_ids.extend(
            self.calls
                .values()
                .map(|call| call.call_id.clone())
                .filter(|call_id| !call_id.is_empty()),
        );
        for key in self.calls.keys().copied().collect::<Vec<_>>() {
            let (added, missing_name) = self.calls.get(&key).map_or((true, true), |call| {
                (call.added, call.display_name.is_empty())
            });
            if added || missing_name {
                continue;
            }
            if self.calls[&key].call_id.is_empty() {
                let base = format!("call_{key}");
                let call_id = crate::unique_identifier(&base, &mut used_call_ids);
                self.calls
                    .get_mut(&key)
                    .expect("call key came from self.calls")
                    .call_id = call_id;
            }
            events.extend(self.add_call_events(key));
        }
        self.finish_response(&mut events);
        events
    }

    /// Marks the stream as failed and emits its terminal event.
    pub(super) fn fail(
        &mut self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Vec<TranslationEvent> {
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

    fn ensure_created(&mut self) -> Vec<TranslationEvent> {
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
        vec![TranslationEvent::ResponseStarted { response }]
    }

    fn inline_content_delta(&mut self, delta: &str) -> Vec<TranslationEvent> {
        self.account(delta.len());
        if self.exceeded_limit() {
            self.inline_think.clear();
            return Vec::new();
        }
        let (thinking, text) = self.inline_think.push(delta);
        self.emit_inline_think_parts(thinking, text)
    }

    fn flush_inline_think(&mut self) -> Vec<TranslationEvent> {
        let (thinking, text) = self.inline_think.flush();
        self.emit_inline_think_parts(thinking, text)
    }

    fn emit_inline_think_parts(
        &mut self,
        thinking: Option<String>,
        text: Option<String>,
    ) -> Vec<TranslationEvent> {
        let mut events = Vec::new();
        if let Some(thinking) = thinking {
            events.extend(self.reasoning_delta_prepaid(&thinking));
        }
        if let Some(text) = text {
            events.extend(self.text_delta_prepaid(&text));
        }
        events
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn gen_id(prefix: &str) -> String {
    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    format!(
        "{prefix}_{}_{}",
        unix_now(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    )
}
