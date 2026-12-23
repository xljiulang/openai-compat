//! Shared reasoning text extraction and internal reasoning-state preservation.

use serde_json::{json, Map, Value};

pub(crate) const REASONING_STATE_FIELD: &str = "openai_compat_reasoning_state";
const STATE_VERSION: u64 = 1;
const STATE_PROFILE: &str = "chat_reasoning_fields";
const CAPTURED_FIELDS: [&str; 6] = [
    "reasoning_details",
    "reasoning",
    "extra_content",
    "encrypted_content",
    "signature",
    "thought_signature",
];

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

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ReasoningState {
    data: Value,
}

impl ReasoningState {
    pub(crate) fn capture_from_chat(value: &Value) -> Option<Self> {
        if let Some(state) = value
            .get(REASONING_STATE_FIELD)
            .and_then(Self::from_extension)
        {
            return Some(state);
        }
        let mut fields = Map::new();
        for field in CAPTURED_FIELDS {
            let Some(value) = value.get(field).filter(|value| !value.is_null()) else {
                continue;
            };
            if field == "reasoning" && !value.is_object() {
                continue;
            }
            fields.insert(field.to_string(), value.clone());
        }
        (!fields.is_empty()).then_some(Self {
            data: Value::Object(fields),
        })
    }

    pub(crate) fn from_extension(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        if object.get("version").and_then(Value::as_u64) != Some(STATE_VERSION) {
            return None;
        }
        if object.get("profile").and_then(Value::as_str) != Some(STATE_PROFILE) {
            return None;
        }
        let data = object.get("data").filter(|value| value.is_object())?;
        Some(Self { data: data.clone() })
    }

    pub(crate) fn to_extension(&self) -> Value {
        json!({
            "version": STATE_VERSION,
            "profile": STATE_PROFILE,
            "data": self.data
        })
    }

    pub(crate) fn estimated_bytes(&self) -> usize {
        serde_json::to_vec(&self.to_extension()).map_or(0, |value| value.len())
    }

    pub(crate) fn merge(&mut self, incoming: Self) {
        let Value::Object(target) = &mut self.data else {
            self.data = incoming.data;
            return;
        };
        let Value::Object(incoming) = incoming.data else {
            return;
        };
        for (key, value) in incoming {
            let existing = target.remove(&key);
            target.insert(key.clone(), merge_value(existing, value, &key));
        }
    }

    /// Restores captured provider fields onto a Chat message.
    pub(crate) fn restore_to_chat(&self, message: &mut Value) {
        let Some(fields) = self.data.as_object() else {
            return;
        };
        for (field, value) in fields {
            if let Some(existing) = message.get_mut(field) {
                *existing = merge_value(Some(existing.take()), value.clone(), field);
            } else {
                message[field] = value.clone();
            }
        }
    }

    pub(crate) fn has_visible_field(&self) -> bool {
        self.data.as_object().is_some_and(|fields| {
            fields.contains_key("reasoning") || fields.contains_key("reasoning_details")
        })
    }
}

fn merge_value(existing: Option<Value>, incoming: Value, field: &str) -> Value {
    let Some(existing) = existing else {
        return incoming;
    };
    match (existing, incoming) {
        (Value::Object(mut left), Value::Object(right)) => {
            for (key, value) in right {
                let old = left.remove(&key);
                left.insert(key.clone(), merge_value(old, value, &key));
            }
            Value::Object(left)
        }
        (Value::Array(mut left), Value::Array(right)) if field == "reasoning_details" => {
            for item in right {
                let index = item.get("index").and_then(Value::as_u64);
                if let Some(index) = index {
                    if let Some(slot) = left.iter_mut().find(|candidate| {
                        candidate.get("index").and_then(Value::as_u64) == Some(index)
                    }) {
                        *slot = merge_value(Some(slot.take()), item, field);
                        continue;
                    }
                }
                if !left.contains(&item) {
                    left.push(item);
                }
            }
            Value::Array(left)
        }
        (Value::Array(mut left), Value::Array(right)) => {
            left.extend(right);
            Value::Array(left)
        }
        (Value::String(mut left), Value::String(right))
            if matches!(field, "text" | "content" | "summary") =>
        {
            left.push_str(&right);
            Value::String(left)
        }
        (_, incoming) => incoming,
    }
}
