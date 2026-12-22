use super::super::media::extract_tool_output_media;
use super::super::{json, TranslationOptions, Value, MISSING_TOOL_OUTPUT};
use super::message::{append_message_text, value_to_text};
use std::collections::{HashMap, HashSet};

pub(super) fn preserve_invalid_tool_calls_as_text(messages: &mut Vec<Value>) {
    let mut output = Vec::with_capacity(messages.len());
    let mut invalid_owners = HashMap::<String, usize>::new();

    for mut message in std::mem::take(messages) {
        if message.get("role").and_then(Value::as_str) == Some("assistant") {
            let mut notes = Vec::new();
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                calls.retain(|call| {
                    let id = call.get("id").and_then(Value::as_str);
                    if let Some(id) = id {
                        invalid_owners.remove(id);
                    }
                    if arguments_are_object(call.pointer("/function/arguments")) {
                        return true;
                    }
                    if let Some(id) = id.filter(|id| !id.is_empty()) {
                        invalid_owners.insert(id.to_string(), output.len());
                    }
                    let name = call
                        .pointer("/function/name")
                        .and_then(Value::as_str)
                        .unwrap_or("<unknown>");
                    let arguments = call
                        .pointer("/function/arguments")
                        .map_or_else(|| "<missing>".to_string(), value_to_text);
                    notes.push(format!(
                        "[Historical tool call with invalid arguments; context only, not a new tool invocation]\nname: {name}\ncall_id: {}\narguments: {arguments}",
                        id.unwrap_or("<missing>")
                    ));
                    false
                });
            }
            if message
                .get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(Vec::is_empty)
            {
                message.as_object_mut().unwrap().remove("tool_calls");
            }
            for note in notes {
                append_message_text(&mut message, &note);
            }
        } else if message.get("role").and_then(Value::as_str) == Some("tool") {
            if let Some((id, owner)) = message
                .get("tool_call_id")
                .and_then(Value::as_str)
                .and_then(|id| invalid_owners.get(id).map(|owner| (id, *owner)))
            {
                let result = message
                    .get("content")
                    .map(value_to_text)
                    .unwrap_or_default();
                append_message_text(
                    &mut output[owner],
                    &format!(
                        "[Historical tool result for invalid call {id}; context only]\n{result}"
                    ),
                );
                continue;
            }
        }
        output.push(message);
    }
    *messages = output;
}

fn arguments_are_object(arguments: Option<&Value>) -> bool {
    match arguments {
        Some(Value::String(arguments)) => {
            serde_json::from_str::<Value>(arguments).is_ok_and(|value| value.is_object())
        }
        Some(Value::Object(_)) => true,
        _ => false,
    }
}

pub(in crate::responses) fn dedupe_function_call_arguments(messages: &mut [Value]) -> usize {
    let mut repaired = 0;
    for call in messages
        .iter_mut()
        .filter_map(|message| message.get_mut("tool_calls"))
        .filter_map(Value::as_array_mut)
        .flatten()
        .filter(|call| call.get("type").and_then(Value::as_str) == Some("function"))
    {
        let Some(arguments) = call.pointer("/function/arguments").and_then(Value::as_str) else {
            continue;
        };
        let Some(deduped) = dedupe_json_object(arguments) else {
            continue;
        };
        let Some(arguments) = call.pointer_mut("/function/arguments") else {
            continue;
        };
        *arguments = Value::String(deduped);
        repaired += 1;
    }
    repaired
}

fn dedupe_json_object(raw: &str) -> Option<String> {
    let DedupedValue {
        value,
        duplicate_keys,
    } = serde_json::from_str::<DedupedValue>(raw).ok()?;
    if !value.is_object() || duplicate_keys == 0 {
        return None;
    }
    Some(super::super::canonical::canonical_json_string(&value))
}

struct DedupedValue {
    value: Value,
    duplicate_keys: usize,
}

impl<'de> serde::Deserialize<'de> for DedupedValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(DedupedVisitor)
    }
}

struct DedupedVisitor;

impl<'de> serde::de::Visitor<'de> for DedupedVisitor {
    type Value = DedupedValue;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::Bool(value),
            duplicate_keys: 0,
        })
    }

    fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::Number(value.into()),
            duplicate_keys: 0,
        })
    }

    fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::Number(value.into()),
            duplicate_keys: 0,
        })
    }

    fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(DedupedValue {
            value: serde_json::Number::from_f64(value).map_or(Value::Null, Value::Number),
            duplicate_keys: 0,
        })
    }

    fn visit_str<E>(self, value: &str) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::String(value.to_string()),
            duplicate_keys: 0,
        })
    }

    fn visit_string<E>(self, value: String) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::String(value),
            duplicate_keys: 0,
        })
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::Null,
            duplicate_keys: 0,
        })
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(DedupedValue {
            value: Value::Null,
            duplicate_keys: 0,
        })
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        serde::Deserialize::deserialize(deserializer)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut values = Vec::new();
        let mut duplicate_keys = 0;
        while let Some(item) = seq.next_element::<DedupedValue>()? {
            duplicate_keys += item.duplicate_keys;
            values.push(item.value);
        }
        Ok(DedupedValue {
            value: Value::Array(values),
            duplicate_keys,
        })
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut values = serde_json::Map::new();
        let mut duplicate_keys = 0;
        while let Some((key, item)) = map.next_entry::<String, DedupedValue>()? {
            if values.insert(key, item.value).is_some() {
                duplicate_keys += 1;
            }
            duplicate_keys += item.duplicate_keys;
        }
        Ok(DedupedValue {
            value: Value::Object(values),
            duplicate_keys,
        })
    }
}

pub(super) fn collapse_system_messages_to_head(messages: &[Value]) -> Vec<Value> {
    enum HeadItem {
        Text(String),
        Message(Value),
    }

    let mut head = Vec::new();
    let mut rest = Vec::with_capacity(messages.len());
    let mut seen_non_system = false;

    for (index, message) in messages.iter().enumerate() {
        let is_system = message.get("role").and_then(Value::as_str) == Some("system");
        if is_system {
            let followed_by_user = messages[index + 1..]
                .iter()
                .find(|next| next.get("role").and_then(Value::as_str) != Some("system"))
                .and_then(|next| next.get("role"))
                .and_then(Value::as_str)
                == Some("user");
            match message.get("content") {
                Some(Value::String(content)) => {
                    let text = content.trim();
                    if text.is_empty() {
                        continue;
                    }
                    if seen_non_system && followed_by_user {
                        rest.push(json!({ "role": "user", "content": text }));
                    } else {
                        head.push(HeadItem::Text(text.to_string()));
                    }
                }
                Some(content) if !content.is_null() => {
                    if seen_non_system && followed_by_user {
                        rest.push(json!({ "role": "user", "content": content.clone() }));
                    } else {
                        head.push(HeadItem::Message(message.clone()));
                    }
                }
                _ => {}
            }
        } else {
            seen_non_system = true;
            rest.push(message.clone());
        }
    }

    let mut output = Vec::with_capacity(rest.len() + head.len());
    let mut pending_text = String::new();
    for item in head {
        match item {
            HeadItem::Text(text) => {
                if !pending_text.is_empty() {
                    pending_text.push_str("\n\n");
                }
                pending_text.push_str(&text);
            }
            HeadItem::Message(message) => {
                if !pending_text.is_empty() {
                    output.push(json!({ "role": "system", "content": pending_text }));
                    pending_text = String::new();
                }
                output.push(message);
            }
        }
    }
    if !pending_text.is_empty() {
        output.push(json!({ "role": "system", "content": pending_text }));
    }
    output.extend(rest);
    output
}

pub(super) fn flush_orphan_outputs(
    messages: &mut Vec<Value>,
    outputs: &mut Vec<Value>,
    options: TranslationOptions,
) {
    for output in std::mem::take(outputs) {
        let call_id = output.get("call_id").and_then(Value::as_str).unwrap_or("");
        let mut media = Vec::new();
        let body = output
            .get("output")
            .map(|value| {
                extract_tool_output_media(value, call_id, &mut media, options)
                    .unwrap_or_else(|| value_to_text(value))
            })
            .unwrap_or_default();
        let marker = if call_id.is_empty() {
            "[tool_result without a matching tool_call]".to_string()
        } else {
            format!("[tool_result without a matching tool_call] (call_id: {call_id})")
        };
        let text = format!("{marker}\n{body}");
        let content = if media.is_empty() {
            Value::String(text)
        } else {
            let mut parts = vec![json!({ "type": "text", "text": text })];
            parts.extend(media);
            Value::Array(parts)
        };
        messages.push(json!({ "role": "user", "content": content }));
    }
}

pub(super) fn flush_pending(messages: &mut Vec<Value>, pending: &mut Option<Value>) {
    if let Some(message) = pending.take() {
        messages.push(message);
    }
}

/// Drops user messages that translate to empty content.
///
/// Codex rebuilds history after compaction and can emit user turns that only
/// carried media or parts this translation does not recognize. Those become an
/// empty string, which strict Chat upstreams reject with "content cannot be
/// empty". Messages carrying only images keep a non-empty parts array and are
/// therefore preserved.
pub(super) fn drop_empty_user_messages(messages: &mut Vec<Value>) {
    messages.retain(|message| {
        if message.get("role").and_then(Value::as_str) != Some("user") {
            return true;
        }
        match message.get("content") {
            Some(Value::String(text)) => !text.is_empty(),
            Some(Value::Array(parts)) => !parts.is_empty(),
            _ => true,
        }
    });
}

pub(super) fn repair_tool_pairing(messages: &mut Vec<Value>) {
    let mut index = 0;
    while index < messages.len() {
        let ids: Vec<String> = messages[index]
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|call| call.get("id").and_then(Value::as_str).map(str::to_string))
            .collect();
        if ids.is_empty() {
            index += 1;
            continue;
        }
        let mut next = index + 1;
        let mut answered = HashSet::new();
        while next < messages.len()
            && messages[next].get("role").and_then(Value::as_str) == Some("tool")
        {
            if let Some(id) = messages[next].get("tool_call_id").and_then(Value::as_str) {
                answered.insert(id.to_string());
            }
            next += 1;
        }
        let missing: Vec<String> = ids
            .into_iter()
            .filter(|id| !answered.contains(id))
            .collect();
        for (offset, id) in missing.iter().enumerate() {
            messages.insert(
                next + offset,
                json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": MISSING_TOOL_OUTPUT
                }),
            );
        }
        index = next + missing.len();
    }
    let mut known_calls = HashSet::new();
    messages.retain(|message| {
        if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
            for id in calls
                .iter()
                .filter_map(|call| call.get("id").and_then(Value::as_str))
            {
                known_calls.insert(id.to_string());
            }
        }
        if message.get("role").and_then(Value::as_str) == Some("tool") {
            message
                .get("tool_call_id")
                .and_then(Value::as_str)
                .is_some_and(|id| known_calls.contains(id))
        } else {
            true
        }
    });
}
