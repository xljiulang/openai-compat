use super::{ResponseCleaner, ToolCallKind, ToolShape, TranslationEvent, Value};
use bytes::Bytes;

/// Stateful Chat chunk to protocol-neutral translation event normalizer.
pub struct ChatEventNormalizer {
    inner: super::stream::ResponsesStream,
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
            inner: super::stream::ResponsesStream::with_shape_and_cleaner(
                response_id,
                model,
                shape,
                cleaner,
            ),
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
            .flat_map(|event| parse_sse_event(&event))
            .collect()
    }

    /// Finishes the normalized response.
    pub fn finish(&mut self) -> Vec<TranslationEvent> {
        self.inner
            .finish()
            .into_iter()
            .flat_map(|event| parse_sse_event(&event))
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
            .flat_map(|event| parse_sse_event(&event))
            .collect()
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
    let response =
        super::response::chat_to_responses_with_cleaner_legacy(chat, model, shape, cleaner)?;
    Ok(events_from_response(&response))
}

fn parse_sse_event(bytes: &Bytes) -> Vec<TranslationEvent> {
    let text = String::from_utf8_lossy(bytes);
    let mut name = None;
    let mut data = None;
    for line in text.lines() {
        if let Some(value) = line.strip_prefix("event:") {
            name = Some(value.trim());
        } else if let Some(value) = line.strip_prefix("data:") {
            data = serde_json::from_str::<Value>(value.trim()).ok();
        }
    }
    let Some(name) = name else {
        return Vec::new();
    };
    let Some(data) = data else {
        return Vec::new();
    };
    event_from_payload(name, data)
}

fn event_from_payload(name: &str, data: Value) -> Vec<TranslationEvent> {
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
        "response.completed" | "response.incomplete" => {
            let Some(response) = data.get("response").cloned() else {
                return Vec::new();
            };
            let mut events = usage_event(&response);
            events.push(TranslationEvent::ResponseCompleted { response });
            events
        }
        "response.failed" => {
            let Some(response) = data.get("response").cloned() else {
                return Vec::new();
            };
            vec![TranslationEvent::ResponseFailed { response }]
        }
        _ => Vec::new(),
    }
}

fn events_from_response(response: &Value) -> Vec<TranslationEvent> {
    let mut started = response.clone();
    started["status"] = Value::String("in_progress".to_string());
    started["output"] = Value::Array(Vec::new());
    let mut events = vec![TranslationEvent::ResponseStarted { response: started }];
    for (output_index, item) in response
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let item_id = item
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        match item.get("type").and_then(Value::as_str) {
            Some("reasoning") => {
                events.push(TranslationEvent::ReasoningStarted {
                    output_index,
                    item_id: item_id.clone(),
                    item: item_start(item),
                });
                if let Some(text) = item
                    .pointer("/summary/0/text")
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                {
                    events.push(TranslationEvent::ReasoningDelta {
                        item_id,
                        output_index,
                        delta: text.to_string(),
                    });
                }
                events.push(TranslationEvent::ReasoningCompleted {
                    output_index,
                    item: item.clone(),
                });
            }
            Some("message") => {
                events.push(TranslationEvent::MessageStarted {
                    output_index,
                    item_id: item_id.clone(),
                    item: item_start(item),
                });
                for part in item
                    .get("content")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => events.push(TranslationEvent::TextDelta {
                            item_id: item_id.clone(),
                            output_index,
                            content_index: 0,
                            delta: part
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        }),
                        Some("refusal") => events.push(TranslationEvent::RefusalDelta {
                            item_id: item_id.clone(),
                            output_index,
                            delta: part
                                .get("refusal")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        }),
                        _ => {}
                    }
                }
                events.push(TranslationEvent::MessageCompleted {
                    output_index,
                    item: item.clone(),
                });
            }
            Some("function_call" | "custom_tool_call" | "tool_search_call") => {
                events.push(tool_started_event(output_index, item.clone()));
                let delta = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .or_else(|| item.get("input").and_then(Value::as_str))
                    .unwrap_or_default();
                if !delta.is_empty() {
                    events.push(TranslationEvent::ToolCallArgumentsDelta {
                        item_id: item_id.clone(),
                        output_index,
                        delta: delta.to_string(),
                    });
                }
                events.push(TranslationEvent::ToolCallCompleted {
                    output_index,
                    item: item.clone(),
                });
            }
            _ => {}
        }
    }
    events.extend(usage_event(response));
    if response.get("status").and_then(Value::as_str) == Some("failed") {
        events.push(TranslationEvent::ResponseFailed {
            response: response.clone(),
        });
    } else {
        events.push(TranslationEvent::ResponseCompleted {
            response: response.clone(),
        });
    }
    events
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

fn item_start(item: &Value) -> Value {
    let mut item = item.clone();
    item["status"] = Value::String("in_progress".to_string());
    item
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
