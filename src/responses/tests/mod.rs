use super::request::history::dedupe_function_call_arguments;
use super::request::{COMPACTION_PLACEHOLDER, COMPACTION_PROMPT, HANDLED_INPUT_TYPES};
use super::*;
use bytes::Bytes;
use serde_json::json;
use std::sync::Arc;

mod aggregation_limits;
mod diagnostics;
mod history_compaction;
mod messages_media;
mod public_entry;
mod reasoning_state;
mod streaming_state;
mod structure;
mod tools;

fn test_cleaner(text: &str) -> String {
    text.replace("secret", "redacted")
}

fn test_cleaner_arc() -> ResponseCleaner {
    Arc::new(test_cleaner)
}

fn terminal_response(events: &[Bytes], event_name: &str) -> Value {
    for event in events {
        let event = std::str::from_utf8(event).unwrap();
        if event.starts_with(&format!("event: {event_name}\n")) {
            let data = event
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .unwrap();
            return serde_json::from_str(data).unwrap();
        }
    }
    panic!("missing terminal event {event_name}");
}

fn named_events(events: &[Bytes], event_name: &str) -> Vec<Value> {
    events
        .iter()
        .filter_map(|event| {
            let event = std::str::from_utf8(event).ok()?;
            if !event.starts_with(&format!("event: {event_name}\n")) {
                return None;
            }
            let data = event.lines().find_map(|line| line.strip_prefix("data: "))?;
            serde_json::from_str(data).ok()
        })
        .collect()
}

fn event_names(events: &[Bytes]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| {
            std::str::from_utf8(event)
                .ok()?
                .lines()
                .find_map(|line| line.strip_prefix("event: ").map(str::to_string))
        })
        .collect()
}

fn output_signature(response: &Value) -> Vec<String> {
    response["output"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|item| match item["type"].as_str() {
            Some("reasoning") => format!(
                "reasoning:{}",
                item["summary"][0]["text"].as_str().unwrap_or_default()
            ),
            Some("message") => {
                let content = item["content"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|part| {
                        format!(
                            "{}:{}",
                            part["type"].as_str().unwrap_or_default(),
                            part["text"]
                                .as_str()
                                .or_else(|| part["refusal"].as_str())
                                .unwrap_or_default()
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("|");
                format!("message:{content}")
            }
            Some("function_call") => format!(
                "function:{}:{}:{}",
                item["name"].as_str().unwrap_or_default(),
                item["namespace"].as_str().unwrap_or_default(),
                item["arguments"].as_str().unwrap_or_default()
            ),
            Some("custom_tool_call") => format!(
                "custom:{}:{}",
                item["name"].as_str().unwrap_or_default(),
                item["input"].as_str().unwrap_or_default()
            ),
            Some("tool_search_call") => {
                format!("tool_search:{}", item["arguments"])
            }
            other => format!("other:{}", other.unwrap_or_default()),
        })
        .collect()
}

fn mixed_translation_fixture() -> (ToolShape, Vec<Value>) {
    let shape = ToolShape::from_request(&json!({
        "tools": [{
            "type": "namespace",
            "name": "fs",
            "tools": [{ "type": "function", "name": "read" }]
        }, {
            "type": "custom",
            "name": "apply_patch"
        }, {
            "type": "tool_search"
        }]
    }));
    let chunks = vec![
        json!({
            "id": "chatcmpl-mixed",
            "model": "upstream-model",
            "created": 42,
            "choices": [{
                "index": 0,
                "delta": {
                    "reasoning_content": "think",
                    "content": " answer",
                    "refusal": "not allowed"
                },
                "finish_reason": null
            }]
        }),
        json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call-read",
                        "function": {
                            "name": "fs__read",
                            "arguments": "{\"path\":"
                        }
                    }, {
                        "index": 1,
                        "id": "call-patch",
                        "function": {
                            "name": "apply_patch",
                            "arguments": "{\"input\":\"patch "
                        }
                    }, {
                        "index": 2,
                        "id": "call-search",
                        "function": {
                            "name": "openai_compat_tool_search",
                            "arguments": "{\"query\":\"CNB "
                        }
                    }]
                },
                "finish_reason": null
            }]
        }),
        json!({
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": { "arguments": "\"a.txt\"}" }
                    }, {
                        "index": 1,
                        "function": { "arguments": "one\"}" }
                    }, {
                        "index": 2,
                        "function": { "arguments": "models\"}" }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }),
        json!({
            "choices": [],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 7,
                "total_tokens": 12
            }
        }),
    ];
    (shape, chunks)
}

fn assert_mixed_tool_events(events: &[TranslationEvent]) {
    let started = events
        .iter()
        .filter_map(|event| match event {
            TranslationEvent::ToolCallStarted {
                output_index,
                item_id,
                raw_name,
                name,
                namespace,
                kind,
                call_id,
                ..
            } => Some((
                *output_index,
                item_id.clone(),
                raw_name.clone(),
                name.clone(),
                namespace.clone(),
                *kind,
                call_id.clone(),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(started.len(), 3);
    let expected_calls = [
        (
            2,
            "fs__read",
            "read",
            Some("fs"),
            ToolCallKind::Function,
            "call-read",
        ),
        (
            3,
            "apply_patch",
            "apply_patch",
            None,
            ToolCallKind::Custom,
            "call-patch",
        ),
        (
            4,
            "openai_compat_tool_search",
            "openai_compat_tool_search",
            None,
            ToolCallKind::ToolSearch,
            "call-search",
        ),
    ];
    for (index, raw_name, name, namespace, kind, call_id) in expected_calls {
        assert!(started.iter().any(|call| {
            call.0 == index
                && call.2 == raw_name
                && call.3 == name
                && call.4.as_deref() == namespace
                && call.5 == kind
                && call.6 == call_id
        }));
    }
    let delta_kinds = events
        .iter()
        .filter_map(|event| match event {
            TranslationEvent::ToolCallArgumentsDelta { kind, .. } => Some(*kind),
            _ => None,
        })
        .collect::<Vec<_>>();
    for kind in [
        ToolCallKind::Function,
        ToolCallKind::Custom,
        ToolCallKind::ToolSearch,
    ] {
        assert!(delta_kinds.contains(&kind), "missing delta kind {kind:?}");
    }
    let completed = events
        .iter()
        .filter_map(|event| match event {
            TranslationEvent::ToolCallCompleted { output_index, item } => Some((
                *output_index,
                item["id"]
                    .as_str()
                    .expect("completed tool item has an id")
                    .to_string(),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    for (output_index, item_id, ..) in &started {
        assert!(completed
            .iter()
            .any(|completed| completed.0 == *output_index && completed.1 == *item_id));
    }
}

fn roles(messages: &[Value]) -> Vec<&str> {
    messages
        .iter()
        .filter_map(|message| message["role"].as_str())
        .collect()
}

fn large_image_data_url() -> String {
    format!("data:image/png;base64,{}", "A".repeat(9000))
}

fn message_content_parts(events: &[TranslationEvent]) -> Vec<(usize, String)> {
    let message_id = events
        .iter()
        .find_map(|event| match event {
            TranslationEvent::MessageStarted { item_id, .. } => Some(item_id.as_str()),
            _ => None,
        })
        .expect("event stream contains an assistant message");
    events
        .iter()
        .filter_map(|event| match event {
            TranslationEvent::MessageContentStarted {
                item_id,
                content_index,
                part,
                ..
            } if item_id == message_id => Some((
                *content_index,
                part.get("type")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            )),
            _ => None,
        })
        .collect()
}
