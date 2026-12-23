use super::{ResponseCleaner, ToolShape, TranslationEvent, Value};

/// Stateful Chat chunk to semantic translation event normalizer.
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
        self.inner.push(chunk)
    }

    /// Finishes the normalized response.
    pub fn finish(&mut self) -> Vec<TranslationEvent> {
        self.inner.finish()
    }

    /// Marks the response failed and returns its terminal events.
    pub fn fail(
        &mut self,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Vec<TranslationEvent> {
        self.inner.fail(code, message)
    }

    /// Normalizes one complete Chat completion with the same state machine
    /// used for streaming chunks.
    ///
    /// # Errors
    ///
    /// Returns a compatibility error when the input is not a JSON object or
    /// when translation fails validation.
    pub fn push_completion(
        &mut self,
        chat: &Value,
    ) -> Result<Vec<TranslationEvent>, crate::error::CompatError> {
        let chunk = completion_to_chunk(chat)?;
        let mut events = self.push(&chunk);
        events.extend(self.finish());
        Ok(events)
    }
}

/// Translates a complete Chat response into the same semantic events emitted
/// by [`ChatEventNormalizer`].
///
/// # Errors
///
/// Returns a compatibility error when the input is not a JSON object or when
/// translation fails validation.
pub fn chat_to_events(
    chat: &Value,
    model: &str,
    shape: &ToolShape,
    cleaner: Option<ResponseCleaner>,
) -> Result<Vec<TranslationEvent>, crate::error::CompatError> {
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

fn completion_to_chunk(chat: &Value) -> Result<Value, crate::error::CompatError> {
    let Some(object) = chat.as_object() else {
        return Err(crate::error::CompatError::new(
            crate::error::ErrorKind::InvalidInput,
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
