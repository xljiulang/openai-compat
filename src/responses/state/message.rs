use super::super::{ResponseCleaner, TranslationEvent, Value};
use super::StateMachine;
use std::borrow::Cow;

fn clean_text<'a>(cleaner: Option<&ResponseCleaner>, text: &'a str) -> Cow<'a, str> {
    cleaner.map_or(Cow::Borrowed(text), |cleaner| {
        Cow::Owned(cleaner.as_ref()(text))
    })
}

#[derive(Clone)]
pub(super) struct TextTrack {
    pub(super) id: String,
    pub(super) index: usize,
    pub(super) text: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MessagePartKind {
    Text,
    Refusal,
}

#[derive(Clone)]
pub(super) struct MessagePartTrack {
    kind: MessagePartKind,
    content_index: usize,
    text: String,
}

#[derive(Clone)]
pub(super) struct MessageTrack {
    id: String,
    index: usize,
    parts: Vec<MessagePartTrack>,
}

impl MessageTrack {
    pub(super) fn new(id: String, index: usize) -> Self {
        Self {
            id,
            index,
            parts: Vec::new(),
        }
    }
}

impl StateMachine {
    pub(super) fn reasoning_start(&mut self) -> Vec<TranslationEvent> {
        if self.reasoning.is_some() {
            return Vec::new();
        }
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let id = super::gen_id("rs");
        self.reasoning = Some(TextTrack {
            id: id.clone(),
            index,
            text: String::new(),
        });
        vec![
            TranslationEvent::ReasoningStarted {
                output_index: index,
                item_id: id.clone(),
                item: super::super::json!({
                    "id": id,
                    "type": "reasoning",
                    "summary": []
                }),
            },
            TranslationEvent::ReasoningPartStarted {
                item_id: id,
                output_index: index,
                summary_index: 0,
                part: super::super::json!({ "type": "summary_text", "text": "" }),
            },
        ]
    }

    pub(super) fn reasoning_done(&mut self) -> Vec<TranslationEvent> {
        let Some(track) = self.reasoning.take() else {
            return Vec::new();
        };
        self.reasoning_pending.clear();
        let item = super::super::json!({
            "id": track.id,
            "type": "reasoning",
            "summary": [{ "type": "summary_text", "text": track.text }]
        });
        self.output.push(item.clone());
        vec![TranslationEvent::ReasoningCompleted {
            output_index: track.index,
            item,
        }]
    }

    pub(super) fn reasoning_delta(&mut self, delta: &str) -> Vec<TranslationEvent> {
        self.account(delta.len());
        if self.exceeded_limit() {
            return Vec::new();
        }
        let mut events = self.reasoning_start();
        let track = self
            .reasoning
            .as_mut()
            .expect("reasoning_start must create a track");
        track.text.push_str(delta);
        events.push(TranslationEvent::ReasoningDelta {
            item_id: track.id.clone(),
            output_index: track.index,
            delta: delta.to_string(),
        });
        events
    }

    pub(super) fn reasoning_text_fragment(&mut self, delta: &str) -> Vec<TranslationEvent> {
        if self.reasoning.is_none() {
            self.account(delta.len());
            if self.exceeded_limit() {
                return Vec::new();
            }
            self.reasoning_pending.push_str(delta);
            if self.reasoning_pending.trim().is_empty() {
                return Vec::new();
            }
            let pending = std::mem::take(&mut self.reasoning_pending);
            return self.reasoning_delta_owned(pending);
        }
        self.reasoning_delta(delta)
    }

    fn reasoning_delta_owned(&mut self, delta: String) -> Vec<TranslationEvent> {
        let mut events = self.reasoning_start();
        let track = self
            .reasoning
            .as_mut()
            .expect("reasoning_start must create a track");
        let event_delta = delta.clone();
        track.text = delta;
        events.push(TranslationEvent::ReasoningDelta {
            item_id: track.id.clone(),
            output_index: track.index,
            delta: event_delta,
        });
        events
    }

    pub(super) fn reasoning_fragment(&self, delta: &Value) -> Option<String> {
        if self.reasoning.is_some() {
            return raw_reasoning_text(delta).or_else(|| raw_reasoning_whitespace(delta));
        }
        raw_reasoning_text(delta).or_else(|| raw_reasoning_whitespace(delta))
    }

    fn start_message(&mut self, events: &mut Vec<TranslationEvent>) -> (String, usize) {
        if let Some(message) = &self.message {
            return (message.id.clone(), message.index);
        }
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let id = super::gen_id("msg");
        self.message = Some(MessageTrack::new(id.clone(), index));
        events.push(TranslationEvent::MessageStarted {
            output_index: index,
            item_id: id.clone(),
            item: super::super::json!({
                "id": id,
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": []
            }),
        });
        (id, index)
    }

    fn start_message_part(
        &mut self,
        kind: MessagePartKind,
        events: &mut Vec<TranslationEvent>,
    ) -> (String, usize, usize) {
        let (item_id, output_index) = self.start_message(events);
        let (content_index, is_new) = {
            let message = self
                .message
                .as_mut()
                .expect("start_message must create a track");
            if let Some(part) = message.parts.iter().find(|part| part.kind == kind) {
                (part.content_index, false)
            } else {
                let content_index = message.parts.len();
                message.parts.push(MessagePartTrack {
                    kind,
                    content_index,
                    text: String::new(),
                });
                (content_index, true)
            }
        };
        if is_new {
            let part = match kind {
                MessagePartKind::Text => {
                    super::super::json!({
                        "type": "output_text",
                        "text": "",
                        "annotations": []
                    })
                }
                MessagePartKind::Refusal => {
                    super::super::json!({ "type": "refusal", "refusal": "" })
                }
            };
            events.push(TranslationEvent::MessageContentStarted {
                item_id: item_id.clone(),
                output_index,
                content_index,
                part,
            });
        }
        (item_id, output_index, content_index)
    }

    pub(super) fn text_delta(&mut self, delta: &str) -> Vec<TranslationEvent> {
        let cleaned = clean_text(self.cleaner.as_ref(), delta);
        if cleaned.is_empty() {
            return Vec::new();
        }
        let delta = cleaned.as_ref();
        self.account(delta.len());
        if self.exceeded_limit() {
            return Vec::new();
        }
        let has_text = self.message.as_ref().is_some_and(|message| {
            message
                .parts
                .iter()
                .any(|part| part.kind == MessagePartKind::Text)
        });
        if !has_text {
            self.text_pending.push_str(delta);
            if self.text_pending.trim().is_empty() {
                return Vec::new();
            }
            let pending = std::mem::take(&mut self.text_pending);
            return self.append_message_part(MessagePartKind::Text, pending);
        }
        self.append_message_part(MessagePartKind::Text, delta.to_string())
    }

    pub(super) fn refusal_delta(&mut self, delta: &str) -> Vec<TranslationEvent> {
        self.account(delta.len());
        if self.exceeded_limit() {
            return Vec::new();
        }
        self.append_message_part(MessagePartKind::Refusal, delta.to_string())
    }

    fn append_message_part(
        &mut self,
        kind: MessagePartKind,
        delta: String,
    ) -> Vec<TranslationEvent> {
        let mut events = Vec::new();
        let (item_id, output_index, content_index) = self.start_message_part(kind, &mut events);
        let message = self
            .message
            .as_mut()
            .expect("start_message_part must keep the message");
        let part = message
            .parts
            .iter_mut()
            .find(|part| part.kind == kind)
            .expect("start_message_part must create the part");
        part.text.push_str(&delta);
        let event = match kind {
            MessagePartKind::Text => TranslationEvent::TextDelta {
                item_id,
                output_index,
                content_index,
                delta,
            },
            MessagePartKind::Refusal => TranslationEvent::RefusalDelta {
                item_id,
                output_index,
                delta,
            },
        };
        events.push(event);
        events
    }

    pub(super) fn finish_message(&mut self) -> Vec<TranslationEvent> {
        self.text_pending.clear();
        let Some(message) = self.message.take() else {
            return Vec::new();
        };
        let content = message
            .parts
            .into_iter()
            .map(|part| match part.kind {
                MessagePartKind::Text => super::super::json!({
                    "type": "output_text",
                    "text": part.text,
                    "annotations": []
                }),
                MessagePartKind::Refusal => super::super::json!({
                    "type": "refusal",
                    "refusal": part.text
                }),
            })
            .collect::<Vec<_>>();
        let item = super::super::json!({
            "id": message.id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": content
        });
        self.output.push(item.clone());
        vec![TranslationEvent::MessageCompleted {
            output_index: message.index,
            item,
        }]
    }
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
