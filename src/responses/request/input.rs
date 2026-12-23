use super::history::{flush_orphan_outputs, flush_pending};
use super::message::{
    append_reasoning, merge_assistant_content, message_content, reasoning_item_text, value_to_text,
};
use super::{json, TranslationOptions, Value, DEGRADED_INPUT_TYPES};
use crate::reasoning::{ReasoningState, REASONING_STATE_FIELD};
use std::collections::HashSet;

fn hosted_item_context(item: &Value) -> String {
    let item_type = item
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let call_id = item
        .get("call_id")
        .and_then(Value::as_str)
        .filter(|call_id| !call_id.is_empty())
        .map_or_else(String::new, |call_id| format!(" call_id={call_id}"));
    format!(
        "[openai_compat hosted_item type={item_type}{call_id}]\n{}\n[/openai_compat hosted_item]",
        super::super::canonical::canonical_json_string(item)
    )
}

// A single table-driven state machine over the Responses input item types. The
// shared `pending`/`media`/`known_call_ids` bookkeeping is what keeps tool turns
// correctly ordered, so it stays in one place rather than in per-type helpers.
#[allow(clippy::too_many_lines)]
pub(super) fn translate_input_items(
    items: &[Value],
    messages: &mut Vec<Value>,
    options: TranslationOptions,
) {
    let mut pending: Option<Value> = None;
    let mut reasoning: Option<String> = None;
    let mut reasoning_state: Option<ReasoningState> = None;
    let mut media: Vec<Value> = Vec::new();
    let mut known_call_ids = HashSet::new();
    let mut used_call_ids = items
        .iter()
        .filter_map(|item| {
            matches!(
                item.get("type").and_then(Value::as_str),
                Some("function_call" | "custom_tool_call" | "tool_search_call")
            )
            .then(|| {
                item.get("call_id")
                    .or_else(|| item.get("id"))
                    .and_then(Value::as_str)
                    .filter(|call_id| !call_id.is_empty())
                    .map(str::to_string)
            })
            .flatten()
        })
        .collect::<HashSet<_>>();
    let mut orphan_outputs = Vec::new();
    for item in items {
        let Some(object) = item.as_object() else {
            continue;
        };
        let item_type = object
            .get("type")
            .and_then(Value::as_str)
            .or_else(|| object.contains_key("role").then_some("message"));
        if !matches!(
            item_type,
            Some("function_call_output" | "custom_tool_call_output" | "tool_search_output")
        ) {
            flush_orphan_outputs(messages, &mut orphan_outputs, options);
        }
        match item_type {
            Some(name) if DEGRADED_INPUT_TYPES.contains(&name) => {
                flush_pending(messages, &mut pending);
                super::super::flush_tool_media(messages, &mut media);
                messages.push(json!({
                    "role": "user",
                    "content": hosted_item_context(item)
                }));
            }
            Some("message") => {
                let role = object.get("role").and_then(Value::as_str).unwrap_or("user");
                let role = if role == "developer" { "system" } else { role };
                if role == "assistant" {
                    if let Some(message) = pending.as_mut() {
                        merge_assistant_content(message, message_content(item, options));
                        continue;
                    }
                }
                flush_pending(messages, &mut pending);
                super::super::flush_tool_media(messages, &mut media);
                if role != "assistant" {
                    reasoning = None;
                    reasoning_state = None;
                }
                let mut message = json!({
                    "role": role,
                    "content": message_content(item, options)
                });
                if role == "assistant" {
                    let item_state = item
                        .get(REASONING_STATE_FIELD)
                        .and_then(ReasoningState::from_extension);
                    if let Some(item_state) = item_state {
                        merge_reasoning_state(&mut reasoning_state, item_state);
                    }
                    attach_reasoning(&mut message, reasoning.take(), reasoning_state.take());
                }
                messages.push(message);
            }
            Some("reasoning") => {
                let text = reasoning_item_text(item);
                append_reasoning(&mut reasoning, text.clone());
                if let Some(state) = item
                    .get(REASONING_STATE_FIELD)
                    .and_then(ReasoningState::from_extension)
                {
                    merge_reasoning_state(&mut reasoning_state, state);
                }
            }
            Some("function_call" | "custom_tool_call" | "tool_search_call") => {
                super::super::flush_tool_media(messages, &mut media);
                let raw_name = object.get("name").and_then(Value::as_str).unwrap_or("");
                let name = if item_type == Some("tool_search_call") {
                    super::super::tools::TOOL_SEARCH_PROXY_NAME.to_string()
                } else {
                    object
                        .get("namespace")
                        .and_then(Value::as_str)
                        .filter(|namespace| !namespace.is_empty())
                        .map_or_else(
                            || raw_name.to_string(),
                            |namespace| super::super::flat_namespace_name(namespace, raw_name),
                        )
                };
                let call_id = object
                    .get("call_id")
                    .or_else(|| object.get("id"))
                    .and_then(Value::as_str)
                    .filter(|call_id| !call_id.is_empty())
                    .map_or_else(
                        || {
                            let base = format!("call_local_{}", known_call_ids.len() + 1);
                            crate::unique_identifier(&base, &mut used_call_ids)
                        },
                        str::to_string,
                    );
                known_call_ids.insert(call_id.clone());
                let arguments = if item_type == Some("custom_tool_call") {
                    json!({
                        "input": object
                            .get("input")
                            .map(value_to_text)
                            .unwrap_or_default()
                    })
                    .to_string()
                } else if item_type == Some("tool_search_call") {
                    object.get("arguments").map_or_else(
                        || "{}".to_string(),
                        super::super::canonical::canonical_json_string,
                    )
                } else {
                    let arguments = object
                        .get("arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if arguments.is_empty() {
                        "{}".to_string()
                    } else {
                        super::super::canonical::canonicalize_object_arguments(arguments)
                            .unwrap_or_else(|| arguments.to_string())
                    }
                };
                let mut call = json!({
                    "id": call_id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments }
                });
                if let Some(extra) = object
                    .get("extra_content")
                    .filter(|value| value.as_object().is_some_and(|extra| !extra.is_empty()))
                {
                    call["extra_content"] = extra.clone();
                }
                if let Some(message) = pending.as_mut() {
                    if let Some(calls) = message["tool_calls"].as_array_mut() {
                        calls.push(call);
                    }
                    attach_reasoning(message, reasoning.take(), reasoning_state.take());
                } else if let Some(message) = messages.last_mut().filter(|message| {
                    message.get("role").and_then(Value::as_str) == Some("assistant")
                }) {
                    if !message.get("tool_calls").is_some_and(Value::is_array) {
                        message["tool_calls"] = json!([]);
                    }
                    message["tool_calls"]
                        .as_array_mut()
                        .expect("tool_calls was initialized as an array")
                        .push(call);
                    if message.get("content").is_none() {
                        message["content"] = Value::Null;
                    }
                    attach_reasoning(message, reasoning.take(), reasoning_state.take());
                } else {
                    let mut message = json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [call]
                    });
                    attach_reasoning(&mut message, reasoning.take(), reasoning_state.take());
                    pending = Some(message);
                }
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                let call_id = object.get("call_id").and_then(Value::as_str).unwrap_or("");
                if call_id.is_empty() || !known_call_ids.contains(call_id) {
                    orphan_outputs.push(item.clone());
                    continue;
                }
                flush_pending(messages, &mut pending);
                let output = object.get("output").unwrap_or(&Value::Null);
                let content =
                    super::super::extract_tool_output_media(output, call_id, &mut media, options)
                        .unwrap_or_else(|| value_to_text(output));
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content
                }));
            }
            Some("input_text" | "input_image" | "input_file" | "input_audio") => {
                flush_pending(messages, &mut pending);
                super::super::flush_tool_media(messages, &mut media);
                messages.push(json!({
                    "role": "user",
                    "content": message_content(item, options)
                }));
            }
            Some("tool_search_output") => {
                let names = object
                    .get("tools")
                    .and_then(Value::as_array)
                    .map(|tools| super::super::declared_tool_names(tools))
                    .unwrap_or_default();
                let text = if names.is_empty() {
                    "[tool search returned no tools]".to_string()
                } else {
                    format!("[tool search loaded: {}]", names.join(", "))
                };
                let call_id = object.get("call_id").and_then(Value::as_str).unwrap_or("");
                if !call_id.is_empty() && known_call_ids.contains(call_id) {
                    flush_pending(messages, &mut pending);
                    let output = object.get("output").map_or(text, value_to_text);
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": output
                    }));
                } else {
                    let mut orphan = item.clone();
                    orphan["output"] = json!(text);
                    orphan_outputs.push(orphan);
                }
            }
            _ => {}
        }
    }
    flush_orphan_outputs(messages, &mut orphan_outputs, options);
    flush_pending(messages, &mut pending);
    super::super::flush_tool_media(messages, &mut media);
}

fn merge_reasoning_state(target: &mut Option<ReasoningState>, incoming: ReasoningState) {
    if let Some(existing) = target {
        existing.merge(incoming);
    } else {
        *target = Some(incoming);
    }
}

fn attach_reasoning(message: &mut Value, text: Option<String>, state: Option<ReasoningState>) {
    let state_has_visible = state
        .as_ref()
        .is_some_and(ReasoningState::has_visible_field);
    if let Some(state) = state {
        state.restore_to_chat(message);
    }
    if state_has_visible {
        return;
    }
    if let Some(text) = text {
        if let Some(existing) = message.get("reasoning_content").and_then(Value::as_str) {
            message["reasoning_content"] = json!(format!("{existing}\n{text}"));
        } else {
            message["reasoning_content"] = json!(text);
        }
    }
}
