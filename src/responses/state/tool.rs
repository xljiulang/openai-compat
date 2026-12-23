use super::super::{
    custom_tool_input, json, normalize_arguments, normalize_tool_search_arguments, ToolCallKind,
    TranslationEvent, Value,
};
use super::StateMachine;

#[derive(Clone)]
pub(super) struct CallTrack {
    pub(super) item_id: String,
    pub(super) call_id: String,
    pub(super) display_name: String,
    pub(super) namespace: Option<String>,
    pub(super) custom: bool,
    pub(super) tool_search: bool,
    pub(super) arguments: String,
    pub(super) emitted_arguments_len: usize,
    pub(super) extra_content: Option<Value>,
    pub(super) output_index: usize,
    pub(super) added: bool,
}

impl CallTrack {
    pub(super) fn new() -> Self {
        Self {
            item_id: String::new(),
            call_id: String::new(),
            display_name: String::new(),
            namespace: None,
            custom: false,
            tool_search: false,
            arguments: String::new(),
            emitted_arguments_len: 0,
            extra_content: None,
            output_index: 0,
            added: false,
        }
    }
}

impl StateMachine {
    fn resolve_tool_key(&self, call: &Value) -> usize {
        let call_id = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty());
        let call_name = call
            .pointer("/function/name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty());
        if let Some(call_id) = call_id {
            if let Some((key, _)) = self
                .calls
                .iter()
                .find(|(_, state)| state.call_id == call_id)
            {
                return *key;
            }
        }
        if let Some(index) = call.get("index").and_then(Value::as_u64) {
            return usize::try_from(index).unwrap_or(usize::MAX - 1);
        }

        let last_key = self.calls.keys().next_back().copied();
        if call_id.is_none() {
            return last_key.unwrap_or(0);
        }
        if let Some(last_key) = last_key {
            if let Some(last) = self.calls.get(&last_key) {
                if last.call_id.is_empty()
                    && call_name.is_none_or(|name| {
                        last.display_name.is_empty() || last.display_name == name
                    })
                {
                    return last_key;
                }
            }
        }
        match last_key {
            Some(key) => key.checked_add(1).unwrap_or(key),
            None => 0,
        }
    }

    // Each branch closes one tool-call kind and shares the completion bookkeeping,
    // so the branches stay side by side for parity.
    #[allow(clippy::too_many_lines)]
    pub(super) fn finish_calls(
        &mut self,
        calls: impl IntoIterator<Item = CallTrack>,
    ) -> Vec<TranslationEvent> {
        let mut events = Vec::new();
        for call in calls {
            if !call.call_id.is_empty() && !self.completed_call_ids.insert(call.call_id.clone()) {
                continue;
            }
            if call.custom {
                let input = custom_tool_input(&call.arguments);
                if !input.is_empty() {
                    events.push(TranslationEvent::ToolCallArgumentsDelta {
                        kind: ToolCallKind::Custom,
                        item_id: call.item_id.clone(),
                        output_index: call.output_index,
                        delta: input.clone(),
                    });
                }
                let item = json!({
                    "id": call.item_id,
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "name": call.display_name,
                    "input": input
                });
                self.output.insert(call.output_index, item.clone());
                events.push(TranslationEvent::ToolCallCompleted {
                    output_index: call.output_index,
                    item,
                });
            } else if call.tool_search {
                let arguments = normalize_tool_search_arguments(&call.arguments);
                let item = json!({
                    "id": call.item_id,
                    "type": "tool_search_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "execution": "client",
                    "arguments": arguments
                });
                self.output.insert(call.output_index, item.clone());
                events.push(TranslationEvent::ToolCallCompleted {
                    output_index: call.output_index,
                    item,
                });
            } else {
                let arguments = if call.arguments.trim().is_empty() {
                    "{}".to_string()
                } else {
                    call.arguments.clone()
                };
                if call.emitted_arguments_len == 0 && call.arguments.trim().is_empty() {
                    events.push(TranslationEvent::ToolCallArgumentsDelta {
                        kind: ToolCallKind::Function,
                        item_id: call.item_id.clone(),
                        output_index: call.output_index,
                        delta: "{}".to_string(),
                    });
                } else if call.emitted_arguments_len < call.arguments.len() {
                    events.push(TranslationEvent::ToolCallArgumentsDelta {
                        kind: ToolCallKind::Function,
                        item_id: call.item_id.clone(),
                        output_index: call.output_index,
                        delta: call.arguments[call.emitted_arguments_len..].to_string(),
                    });
                }
                let mut item = json!({
                    "id": call.item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "name": call.display_name,
                    "arguments": arguments
                });
                if let Some(namespace) = call.namespace {
                    item["namespace"] = json!(namespace);
                }
                if let Some(extra_content) = call.extra_content {
                    item["extra_content"] = extra_content;
                }
                self.output.insert(call.output_index, item.clone());
                events.push(TranslationEvent::ToolCallCompleted {
                    output_index: call.output_index,
                    item,
                });
            }
        }
        events
    }

    pub(super) fn finish_added_calls(&mut self) -> Vec<TranslationEvent> {
        let keys = self
            .calls
            .iter()
            .filter_map(|(key, call)| {
                (call.added
                    && !call.display_name.is_empty()
                    && (call.custom || call.tool_search || !normalize_arguments(&call.arguments).1))
                    .then_some(*key)
            })
            .collect::<Vec<_>>();
        let mut events = Vec::new();
        for key in keys {
            let Some(call) = self.calls.remove(&key) else {
                continue;
            };
            events.extend(self.finish_calls(std::iter::once(call)));
        }
        events
    }

    pub(super) fn flush_ready_calls(&mut self) -> Vec<TranslationEvent> {
        let mut events = Vec::new();
        loop {
            let key = self.next_call_key_to_add;
            let Some(state) = self.calls.get(&key) else {
                break;
            };
            if state.added {
                self.next_call_key_to_add = self.next_call_key_to_add.saturating_add(1);
                continue;
            }
            if state.call_id.is_empty() || state.display_name.is_empty() {
                break;
            }
            events.extend(self.add_call_events(key));
            self.next_call_key_to_add = self.next_call_key_to_add.saturating_add(1);
        }
        events
    }

    pub(super) fn add_call_events(&mut self, key: usize) -> Vec<TranslationEvent> {
        let Some(state) = self.calls.get(&key) else {
            return Vec::new();
        };
        if state.added || state.call_id.is_empty() || state.display_name.is_empty() {
            return Vec::new();
        }

        let raw_name = state.display_name.clone();
        let call_id = state.call_id.clone();
        let arguments = state.arguments.clone();
        let extra_content = state.extra_content.clone();
        let (display_name, namespace) = self.shape.resolve(&raw_name);
        let custom = self.shape.is_custom(&display_name);
        let tool_search = self.shape.is_tool_search(&display_name);
        let kind = if custom {
            ToolCallKind::Custom
        } else if tool_search {
            ToolCallKind::ToolSearch
        } else {
            ToolCallKind::Function
        };
        let output_index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        let item_id = super::gen_id(if custom {
            "ctc"
        } else if tool_search {
            "tsc"
        } else {
            "fc"
        });

        let Some(state) = self.calls.get_mut(&key) else {
            return Vec::new();
        };
        state.added = true;
        state.display_name.clone_from(&display_name);
        state.namespace.clone_from(&namespace);
        state.custom = custom;
        state.tool_search = tool_search;
        state.output_index = output_index;
        state.item_id.clone_from(&item_id);

        let item = if custom {
            json!({
                "id": item_id,
                "type": "custom_tool_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": display_name,
                "input": ""
            })
        } else if tool_search {
            json!({
                "id": item_id,
                "type": "tool_search_call",
                "status": "in_progress",
                "call_id": call_id,
                "execution": "client",
                "arguments": {}
            })
        } else {
            let mut item = json!({
                "id": item_id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": display_name,
                "arguments": ""
            });
            if let Some(ref namespace) = namespace {
                item["namespace"] = json!(namespace);
            }
            if let Some(ref extra_content) = extra_content {
                item["extra_content"] = extra_content.clone();
            }
            item
        };

        let mut events = vec![TranslationEvent::ToolCallStarted {
            output_index,
            item_id: item_id.clone(),
            raw_name,
            name: display_name.clone(),
            namespace: namespace.clone(),
            kind,
            call_id: call_id.clone(),
            extra_content: extra_content.clone(),
            item,
        }];
        if !custom && !arguments.trim().is_empty() {
            events.push(TranslationEvent::ToolCallArgumentsDelta {
                kind,
                item_id: item_id.clone(),
                output_index,
                delta: arguments,
            });
            state.emitted_arguments_len = state.arguments.len();
        }
        events
    }

    pub(super) fn tool_delta(&mut self, call: &Value) -> Vec<TranslationEvent> {
        let tool_index = self.resolve_tool_key(call);
        let mut events = Vec::new();
        let was_added = self.calls.get(&tool_index).is_some_and(|track| track.added);
        let arguments = call
            .pointer("/function/arguments")
            .and_then(Value::as_str)
            .unwrap_or("");
        let metadata_bytes = call
            .get("id")
            .and_then(Value::as_str)
            .map_or(0, str::len)
            .saturating_add(
                call.pointer("/function/name")
                    .and_then(Value::as_str)
                    .map_or(0, str::len),
            )
            .saturating_add(
                call.get("extra_content")
                    .and_then(|value| serde_json::to_vec(value).ok())
                    .map_or(0, |value| value.len()),
            );
        self.account(arguments.len().saturating_add(metadata_bytes));
        if self.exceeded_limit() {
            return events;
        }
        let state = self.calls.entry(tool_index).or_insert_with(CallTrack::new);
        if !state.added {
            if let Some(call_id) = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|call_id| !call_id.is_empty())
            {
                state.call_id = call_id.to_string();
            }
            if let Some(name) = call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
            {
                state.display_name = name.to_string();
            }
        }
        if let Some(extra) = call
            .get("extra_content")
            .filter(|value| value.as_object().is_some_and(|extra| !extra.is_empty()))
        {
            state.extra_content = Some(extra.clone());
        }
        state.arguments.push_str(arguments);
        let kind = if state.custom {
            ToolCallKind::Custom
        } else if state.tool_search {
            ToolCallKind::ToolSearch
        } else {
            ToolCallKind::Function
        };
        let existing = was_added.then(|| (state.item_id.clone(), state.output_index, kind));

        events.extend(self.flush_ready_calls());
        if let Some((item_id, output_index, kind)) = existing {
            if kind == ToolCallKind::Custom {
                return events;
            }
            let state = self
                .calls
                .get_mut(&tool_index)
                .expect("added tool call state must remain available");
            let pending = &state.arguments[state.emitted_arguments_len..];
            if !pending.is_empty() {
                events.push(TranslationEvent::ToolCallArgumentsDelta {
                    kind,
                    item_id,
                    output_index,
                    delta: pending.to_string(),
                });
                state.emitted_arguments_len = state.arguments.len();
            }
        }
        events
    }
}
