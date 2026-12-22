use super::{ResponseCleaner, ToolCallKind, ToolShape, TranslationEvent, Value};

/// Stateful Chat chunk to protocol-neutral translation event normalizer.
pub struct ChatEventNormalizer {
    inner: super::state::StateMachine,
}

impl ChatEventNormalizer {
    /// Creates a normalizer for one downstream Responses request.
    #[must_use]
    pub fn new(response_id: String, model: String, shape: ToolShape) -> Self {
        Self::with_shape_and_cleaner(response_id, model, shape, None)
    }

    /// Creates a normalizer with an optional assistant text cleaner.
    #[must_use]
    pub fn with_shape_and_cleaner(
        response_id: String,
        model: String,
        shape: ToolShape,
        cleaner: Option<ResponseCleaner>,
    ) -> Self {
        Self {
            inner: super::state::StateMachine::new(response_id, model, shape, cleaner),
        }
    }

    /// Caps the amount of retained translated output.
    #[must_use]
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.inner = self.inner.with_max_bytes(max_bytes);
        self
    }

    /// Normalizes one Chat completion chunk.
    pub fn push(&mut self, chunk: &Value) -> Vec<TranslationEvent> {
        self.inner
            .push(chunk)
            .into_iter()
            .flat_map(event_from_raw)
            .collect()
    }

    /// Finishes the normalized response.
    pub fn finish(&mut self) -> Vec<TranslationEvent> {
        self.inner
            .finish()
            .into_iter()
            .flat_map(event_from_raw)
            .collect()
    }

    /// Marks the response failed and returns its terminal events.
    pub fn fail(
        &mut self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Vec<TranslationEvent> {
        self.inner
            .fail(code, message)
            .into_iter()
            .flat_map(event_from_raw)
            .collect()
    }

    /// Normalizes one complete Chat completion with the same state machine
    /// used for streaming chunks.
    pub fn push_completion(
        &mut self,
        chat: &Value,
    ) -> Result<Vec<TranslationEvent>, crate::CompatError> {
        let chunk = completion_to_chunk(chat)?;
        let mut events = self.push(&chunk);
        events.extend(self.finish());
        Ok(events)
    }
}

/// Translates a complete Chat response into the same semantic events emitted
/// by [`ChatEventNormalizer`].
pub fn chat_to_events(
    chat: &Value,
    model: &str,
    shape: &ToolShape,
    cleaner: Option<ResponseCleaner>,
) -> Result<Vec<TranslationEvent>, crate::CompatError> {
    let mut normalizer = ChatEventNormalizer::with_shape_and_cleaner(
        response_id_for_chat(chat),
        model.to_string(),
        shape.clone(),
        cleaner,
    );
    normalizer.push_completion(chat)
}

fn response_id_for_chat(chat: &Value) -> String {
    let chat_id = chat
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .unwrap_or("chatcmpl-local");
    format!("resp_{}", chat_id.trim_start_matches("chatcmpl-"))
}

fn completion_to_chunk(chat: &Value) -> Result<Value, crate::CompatError> {
    let Some(object) = chat.as_object() else {
        return Err(crate::CompatError::new(
            crate::ErrorKind::InvalidInput,
            "invalid_request",
            "invalid_request_error",
            "Chat completion must be a JSON object",
        ));
    };
    let choices = object
        .get("choices")
        .and_then(Value::as_array)
        .map(|choices| {
            choices
                .iter()
                .map(|choice| {
                    let message = choice
                        .get("message")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    let mut delta = message.clone();
                    if let Some(parts) = message.get("content").and_then(Value::as_array) {
                        let mut text = String::new();
                        let mut refusal = String::new();
                        for part in parts {
                            match part.get("type").and_then(Value::as_str) {
                                Some("text" | "output_text") => {
                                    if let Some(value) = part.get("text").and_then(Value::as_str) {
                                        text.push_str(value);
                                    }
                                }
                                Some("refusal") => {
                                    if let Some(value) = part.get("refusal").and_then(Value::as_str)
                                    {
                                        refusal.push_str(value);
                                    }
                                }
                                _ => {}
                            }
                        }
                        delta["content"] = Value::String(text);
                        if !refusal.is_empty() {
                            delta["refusal"] = Value::String(refusal);
                        }
                    }
                    serde_json::json!({
                        "index": choice.get("index").cloned().unwrap_or(Value::from(0)),
                        "delta": delta,
                        "finish_reason": choice.get("finish_reason").cloned().unwrap_or(Value::Null)
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let mut chunk = serde_json::Map::new();
    for field in [
        "id",
        "model",
        "created",
        "service_tier",
        "system_fingerprint",
        "usage",
        "error",
    ] {
        if let Some(value) = object.get(field) {
            chunk.insert(field.to_string(), value.clone());
        }
    }
    chunk.insert("choices".to_string(), Value::Array(choices));
    Ok(Value::Object(chunk))
}

fn event_from_raw(event: super::state::RawEvent) -> Vec<TranslationEvent> {
    let name = event.name;
    let data = event.data;
    let error = event.error;
    match name {
        "response.created" => data
            .get("response")
            .cloned()
            .map(|response| vec![TranslationEvent::ResponseStarted { response }])
            .unwrap_or_default(),
        "response.output_item.added" => {
            let Some(item) = data.get("item").cloned() else {
                return Vec::new();
            };
            let output_index = data
                .get("output_index")
                .and_then(Value::as_u64)
                .and_then(|index| usize::try_from(index).ok())
                .unwrap_or(0);
            let item_id = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            match item.get("type").and_then(Value::as_str) {
                Some("reasoning") => vec![TranslationEvent::ReasoningStarted {
                    output_index,
                    item_id,
                    item,
                }],
                Some("message") => vec![TranslationEvent::MessageStarted {
                    output_index,
                    item_id,
                    item,
                }],
                Some("function_call" | "custom_tool_call" | "tool_search_call") => {
                    vec![tool_started_event(output_index, item)]
                }
                _ => Vec::new(),
            }
        }
        "response.reasoning_summary_part.added" => {
            vec![TranslationEvent::ReasoningPartStarted {
                item_id: data
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                output_index: output_index(&data),
                summary_index: data
                    .get("summary_index")
                    .and_then(Value::as_u64)
                    .and_then(|index| usize::try_from(index).ok())
                    .unwrap_or(0),
                part: data.get("part").cloned().unwrap_or(Value::Null),
            }]
        }
        "response.content_part.added" => {
            vec![TranslationEvent::MessageContentStarted {
                item_id: data
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                output_index: output_index(&data),
                content_index: content_index(&data),
                part: data.get("part").cloned().unwrap_or(Value::Null),
            }]
        }
        "response.reasoning_summary_text.delta" => vec![TranslationEvent::ReasoningDelta {
            item_id: data
                .get("item_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            output_index: output_index(&data),
            delta: data
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        }],
        "response.output_text.delta" => vec![TranslationEvent::TextDelta {
            item_id: data
                .get("item_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            output_index: output_index(&data),
            content_index: content_index(&data),
            delta: data
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        }],
        "response.refusal.delta" => vec![TranslationEvent::RefusalDelta {
            item_id: data
                .get("item_id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            output_index: output_index(&data),
            delta: data
                .get("delta")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        }],
        "response.function_call_arguments.delta" | "response.custom_tool_call_input.delta" => {
            vec![TranslationEvent::ToolCallArgumentsDelta {
                kind: if name == "response.custom_tool_call_input.delta" {
                    ToolCallKind::Custom
                } else {
                    ToolCallKind::Function
                },
                item_id: data
                    .get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                output_index: output_index(&data),
                delta: data
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            }]
        }
        "response.output_item.done" => {
            let Some(item) = data.get("item").cloned() else {
                return Vec::new();
            };
            match item.get("type").and_then(Value::as_str) {
                Some("reasoning") => vec![TranslationEvent::ReasoningCompleted {
                    output_index: output_index(&data),
                    item,
                }],
                Some("message") => vec![TranslationEvent::MessageCompleted {
                    output_index: output_index(&data),
                    item,
                }],
                Some("function_call" | "custom_tool_call" | "tool_search_call") => {
                    vec![TranslationEvent::ToolCallCompleted {
                        output_index: output_index(&data),
                        item,
                    }]
                }
                _ => Vec::new(),
            }
        }
        "response.completed" => {
            let Some(response) = data.get("response").cloned() else {
                return Vec::new();
            };
            let mut events = usage_event(&response);
            events.push(TranslationEvent::ResponseCompleted { response });
            events
        }
        "response.incomplete" => {
            let Some(response) = data.get("response").cloned() else {
                return Vec::new();
            };
            let reason = response
                .pointer("/incomplete_details/reason")
                .and_then(Value::as_str)
                .unwrap_or("stream_incomplete")
                .to_string();
            let mut events = usage_event(&response);
            events.push(TranslationEvent::ResponseIncomplete { response, reason });
            events
        }
        "response.failed" => {
            let Some(response) = data.get("response").cloned() else {
                return Vec::new();
            };
            let error = error.unwrap_or_else(|| {
                crate::CompatError::new(
                    crate::ErrorKind::Upstream,
                    "upstream_error",
                    "upstream_error",
                    "upstream Chat response failed",
                )
            });
            vec![TranslationEvent::ResponseFailed { response, error }]
        }
        _ => Vec::new(),
    }
}

fn tool_started_event(output_index: usize, item: Value) -> TranslationEvent {
    let kind = match item.get("type").and_then(Value::as_str) {
        Some("custom_tool_call") => ToolCallKind::Custom,
        Some("tool_search_call") => ToolCallKind::ToolSearch,
        _ => ToolCallKind::Function,
    };
    TranslationEvent::ToolCallStarted {
        output_index,
        item_id: item
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        raw_name: item
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        name: item
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        namespace: item
            .get("namespace")
            .and_then(Value::as_str)
            .map(str::to_string),
        kind,
        call_id: item
            .get("call_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        extra_content: item.get("extra_content").cloned(),
        item,
    }
}

fn usage_event(response: &Value) -> Vec<TranslationEvent> {
    response
        .get("usage")
        .filter(|usage| !usage.is_null())
        .cloned()
        .map(|usage| vec![TranslationEvent::Usage { usage }])
        .unwrap_or_default()
}

fn output_index(data: &Value) -> usize {
    data.get("output_index")
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
        .unwrap_or(0)
}

fn content_index(data: &Value) -> usize {
    data.get("content_index")
        .and_then(Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
        .unwrap_or(0)
}
