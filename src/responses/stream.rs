use super::{
    ChatEventNormalizer, ResponseCleaner, ToolCallKind, ToolShape, TranslationEvent, Value,
};
use bytes::Bytes;
use serde_json::json;
use std::io::Write as _;

/// Stateful Chat chunk to Responses SSE renderer.
pub struct ResponsesStream {
    normalizer: ChatEventNormalizer,
}

impl ResponsesStream {
    /// Creates a translator for one downstream Responses request.
    #[must_use]
    pub fn new(response_id: String, model: String) -> Self {
        Self::with_shape(response_id, model, ToolShape::default())
    }

    /// Creates a translator with request-local tool metadata.
    #[must_use]
    pub fn with_shape(response_id: String, model: String, shape: ToolShape) -> Self {
        Self::with_shape_and_cleaner(response_id, model, shape, None)
    }

    /// Creates a translator with a caller-supplied assistant text cleaner.
    #[must_use]
    pub fn with_shape_and_cleaner(
        response_id: String,
        model: String,
        shape: ToolShape,
        cleaner: Option<ResponseCleaner>,
    ) -> Self {
        Self {
            normalizer: ChatEventNormalizer::with_shape_and_cleaner(
                response_id,
                model,
                shape,
                cleaner,
            ),
        }
    }

    /// Caps how much translated output the stream keeps in memory.
    #[must_use]
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.normalizer = self.normalizer.with_max_bytes(max_bytes);
        self
    }

    /// Translates one Chat completion chunk into Responses SSE events.
    pub fn push(&mut self, chunk: &Value) -> Vec<Bytes> {
        render_events(self.normalizer.push(chunk))
    }

    /// Emits terminal Responses SSE events exactly once.
    pub fn finish(&mut self) -> Vec<Bytes> {
        render_events(self.normalizer.finish())
    }

    /// Marks the response failed and emits its terminal SSE event.
    pub fn fail(&mut self, code: impl Into<String>, message: impl Into<String>) -> Vec<Bytes> {
        render_events(self.normalizer.fail(code, message))
    }
}

fn render_events(events: Vec<TranslationEvent>) -> Vec<Bytes> {
    let mut rendered = Vec::with_capacity(events.len());
    for event in events {
        match event {
            TranslationEvent::ResponseCompleted { response } => {
                rendered.push(sse_event(
                    "response.completed",
                    json!({ "type": "response.completed", "response": response }),
                ));
            }
            TranslationEvent::ResponseIncomplete {
                mut response,
                reason,
            } => {
                response["status"] = Value::String("incomplete".to_string());
                response["incomplete_details"] = json!({ "reason": reason });
                rendered.push(sse_event(
                    "response.incomplete",
                    json!({ "type": "response.incomplete", "response": response }),
                ));
            }
            TranslationEvent::ResponseFailed {
                mut response,
                error,
            } => {
                response["status"] = Value::String("failed".to_string());
                response["error"] = error_json(&error);
                rendered.push(sse_event(
                    "response.failed",
                    json!({ "type": "response.failed", "response": response }),
                ));
            }
            other => rendered.extend(render_event(&other)),
        }
    }
    rendered
}

fn render_event(event: &TranslationEvent) -> Vec<Bytes> {
    match event {
        TranslationEvent::ResponseStarted { response } => vec![
            sse_event(
                "response.created",
                json!({ "type": "response.created", "response": response }),
            ),
            sse_event(
                "response.in_progress",
                json!({ "type": "response.in_progress", "response": response }),
            ),
        ],
        TranslationEvent::ReasoningStarted {
            output_index, item, ..
        } => vec![sse_event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item
            }),
        )],
        TranslationEvent::ReasoningPartStarted {
            item_id,
            output_index,
            summary_index,
            part,
        } => vec![sse_event(
            "response.reasoning_summary_part.added",
            json!({
                "type": "response.reasoning_summary_part.added",
                "item_id": item_id,
                "output_index": output_index,
                "summary_index": summary_index,
                "part": part
            }),
        )],
        TranslationEvent::ReasoningDelta {
            item_id,
            output_index,
            delta,
        } => vec![sse_event(
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "summary_index": 0,
                "delta": delta
            }),
        )],
        TranslationEvent::ReasoningCompleted { output_index, item } => {
            let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
            let text = item
                .pointer("/summary/0/text")
                .and_then(Value::as_str)
                .unwrap_or_default();
            vec![
                sse_event(
                    "response.reasoning_summary_text.done",
                    json!({
                        "type": "response.reasoning_summary_text.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text
                    }),
                ),
                sse_event(
                    "response.reasoning_summary_part.done",
                    json!({
                        "type": "response.reasoning_summary_part.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "part": { "type": "summary_text", "text": text }
                    }),
                ),
                sse_output_item_done(*output_index, item),
            ]
        }
        TranslationEvent::MessageStarted {
            output_index, item, ..
        } => vec![sse_event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item
            }),
        )],
        TranslationEvent::MessageContentStarted {
            item_id,
            output_index,
            content_index,
            part,
        } => vec![sse_event(
            "response.content_part.added",
            json!({
                "type": "response.content_part.added",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": content_index,
                "part": part
            }),
        )],
        TranslationEvent::TextDelta {
            item_id,
            output_index,
            content_index,
            delta,
        } => vec![sse_event(
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": content_index,
                "delta": delta
            }),
        )],
        TranslationEvent::RefusalDelta {
            item_id,
            output_index,
            delta,
        } => vec![sse_event(
            "response.refusal.delta",
            json!({
                "type": "response.refusal.delta",
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": delta
            }),
        )],
        TranslationEvent::MessageCompleted { output_index, item } => {
            render_message_completed(*output_index, item)
        }
        TranslationEvent::ToolCallStarted {
            output_index, item, ..
        } => vec![sse_event(
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item
            }),
        )],
        TranslationEvent::ToolCallArgumentsDelta {
            kind,
            item_id,
            output_index,
            delta,
        } => {
            let name = match kind {
                ToolCallKind::Custom => "response.custom_tool_call_input.delta",
                _ => "response.function_call_arguments.delta",
            };
            vec![sse_event(
                name,
                json!({
                    "type": name,
                    "item_id": item_id,
                    "output_index": output_index,
                    "delta": delta
                }),
            )]
        }
        TranslationEvent::ToolCallCompleted { output_index, item } => {
            render_tool_completed(*output_index, item)
        }
        TranslationEvent::Usage { .. } => Vec::new(),
        TranslationEvent::ResponseCompleted { response } => {
            vec![sse_event(
                "response.completed",
                json!({ "type": "response.completed", "response": response }),
            )]
        }
        TranslationEvent::ResponseIncomplete { response, reason } => {
            let mut response = response.clone();
            response["status"] = Value::String("incomplete".to_string());
            response["incomplete_details"] = json!({ "reason": reason });
            vec![sse_event(
                "response.incomplete",
                json!({ "type": "response.incomplete", "response": response }),
            )]
        }
        TranslationEvent::ResponseFailed { response, error } => {
            let mut response = response.clone();
            response["status"] = Value::String("failed".to_string());
            response["error"] = error_json(error);
            vec![sse_event(
                "response.failed",
                json!({ "type": "response.failed", "response": response }),
            )]
        }
    }
}

fn render_message_completed(output_index: usize, item: &Value) -> Vec<Bytes> {
    let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
    let content = item
        .get("content")
        .and_then(Value::as_array)
        .and_then(|parts| parts.first());
    let Some(content) = content else {
        return vec![sse_output_item_done(output_index, item)];
    };
    match content.get("type").and_then(Value::as_str) {
        Some("refusal") => {
            let refusal = content
                .get("refusal")
                .and_then(Value::as_str)
                .unwrap_or_default();
            vec![
                sse_event(
                    "response.refusal.done",
                    json!({
                        "type": "response.refusal.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "refusal": refusal
                    }),
                ),
                sse_event(
                    "response.content_part.done",
                    json!({
                        "type": "response.content_part.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": content
                    }),
                ),
                sse_output_item_done(output_index, item),
            ]
        }
        _ => {
            let text = content
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default();
            vec![
                sse_event(
                    "response.output_text.done",
                    json!({
                        "type": "response.output_text.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                        "annotations": []
                    }),
                ),
                sse_event(
                    "response.content_part.done",
                    json!({
                        "type": "response.content_part.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": content
                    }),
                ),
                sse_output_item_done(output_index, item),
            ]
        }
    }
}

fn render_tool_completed(output_index: usize, item: &Value) -> Vec<Bytes> {
    let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
    match item.get("type").and_then(Value::as_str) {
        Some("custom_tool_call") => {
            let input = item
                .get("input")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let mut events = vec![sse_event(
                "response.custom_tool_call_input.done",
                json!({
                    "type": "response.custom_tool_call_input.done",
                    "item_id": item_id,
                    "output_index": output_index,
                    "input": input
                }),
            )];
            events.push(sse_output_item_done(output_index, item));
            events
        }
        Some("tool_search_call") => vec![sse_output_item_done(output_index, item)],
        _ => {
            let arguments = item
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}");
            vec![
                sse_event(
                    "response.function_call_arguments.done",
                    json!({
                        "type": "response.function_call_arguments.done",
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": arguments
                    }),
                ),
                sse_output_item_done(output_index, item),
            ]
        }
    }
}

fn sse_event(name: &str, data: Value) -> Bytes {
    let mut event = Vec::with_capacity(96);
    write!(event, "event: {name}\ndata: ").expect("writing to Vec cannot fail");
    serde_json::to_writer(&mut event, &data).expect("SSE event data is serializable");
    event.extend_from_slice(b"\n\n");
    Bytes::from(event)
}

fn sse_output_item_done(output_index: usize, item: &Value) -> Bytes {
    sse_event(
        "response.output_item.done",
        json!({
            "type": "response.output_item.done",
            "output_index": output_index,
            "item": item
        }),
    )
}

pub use super::state::reasoning_text;

fn error_json(error: &crate::CompatError) -> Value {
    json!({
        "type": error.error_type(),
        "code": error.code(),
        "message": error.message(),
        "param": error.param(),
        "retryable": error.retryable()
    })
}
