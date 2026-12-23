use super::*;

#[test]
fn converts_paired_tool_search_history_to_function_call_and_tool_result() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "tool_search_call",
                "call_id": "call_search",
                "arguments": { "query": "mail" }
            },
            {
                "type": "tool_search_output",
                "call_id": "call_search",
                "tools": [{
                    "type": "function",
                    "name": "search_mail",
                    "parameters": { "type": "object", "properties": {} }
                }]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool"]);
    assert_eq!(
        messages[0]["tool_calls"][0]["function"]["name"],
        "openai_compat_tool_search"
    );
    assert_eq!(
        messages[0]["tool_calls"][0]["function"]["arguments"],
        "{\"query\":\"mail\"}"
    );
    assert_eq!(messages[1]["tool_call_id"], "call_search");
    assert_eq!(chat["tools"][0]["function"]["name"], "search_mail");
}

#[test]
fn preserves_tool_extra_content_in_history_and_response() {
    let extra = json!({
        "google": { "thought_signature": "sig-abc" }
    });
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": "{}",
                "extra_content": extra
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    assert_eq!(chat["messages"][0]["tool_calls"][0]["extra_content"], extra);

    let response = chat_to_responses(
        &json!({
            "id": "chatcmpl-extra",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "extra_content": extra,
                        "function": {
                            "name": "read_file",
                            "arguments": "{}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }),
        "model",
        &ToolShape::default(),
    )
    .unwrap();
    assert_eq!(response["output"][0]["extra_content"], extra);
}

#[test]
fn normalizes_trace_sized_tool_history_without_leaving_dangling_calls() {
    let mut input = Vec::new();
    for index in 0..9 {
        input.push(json!({
            "type": "message",
            "role": "developer",
            "content": format!("system {index}")
        }));
    }

    let mut emitted_outputs = 0;
    for group in 0..10 {
        let call_count = if group == 9 { 24 } else { 18 };
        for call in 0..call_count {
            input.push(json!({
                "type": "function_call",
                "call_id": format!("call_{group}_{call}"),
                "name": "read_file",
                "arguments": "{}"
            }));
        }
        let output_count = if emitted_outputs < 18 {
            2
        } else if emitted_outputs < 21 {
            3
        } else {
            0
        };
        for call in 0..output_count {
            input.push(json!({
                "type": "function_call_output",
                "call_id": format!("call_{group}_{call}"),
                "output": "ok"
            }));
            emitted_outputs += 1;
        }
    }

    let chat = responses_to_chat(
        &json!({
            "model": "model",
            "input": input
        }),
        false,
    )
    .unwrap();
    let messages = chat["messages"].as_array().unwrap();
    let system_count = messages
        .iter()
        .filter(|message| message["role"] == "system")
        .count();
    let assistant_count = messages
        .iter()
        .filter(|message| message["role"] == "assistant")
        .count();
    let tool_count = messages
        .iter()
        .filter(|message| message["role"] == "tool")
        .count();
    let call_count = messages
        .iter()
        .filter_map(|message| message["tool_calls"].as_array())
        .flatten()
        .count();

    assert_eq!(system_count, 1);
    assert_eq!(assistant_count, 10);
    assert_eq!(tool_count, 186);
    assert_eq!(call_count, 186);
}

#[test]
fn keeps_tools_on_non_compaction_turns_with_compaction_history() {
    let request = json!({
        "input": [
            { "type": "compaction", "summary": "earlier work" },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "next step" }]
            }
        ],
        "tools": [{ "type": "function", "name": "read" }],
        "text": { "format": { "type": "json_object" } }
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(chat["tools"][0]["function"]["name"], "read");
    assert_eq!(chat["response_format"]["type"], "json_object");
}

#[test]
fn uses_plaintext_compaction_summary_when_available() {
    let request = json!({
        "input": [
            { "type": "compaction", "summary": "we shipped the parser" },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "continue" }]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(chat["messages"][0]["content"], "we shipped the parser");
}

#[test]
fn replaces_encrypted_compaction_with_placeholder() {
    let request = json!({
        "input": [
            { "type": "compaction", "encrypted_content": "gAAAAABm" },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "continue" }]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["user", "user"]);
    assert_eq!(messages[0]["content"], COMPACTION_PLACEHOLDER);
    assert_eq!(messages[1]["content"], "continue");
}

#[test]
fn compaction_turn_rewrites_trigger_and_drops_tool_fields() {
    let request = json!({
        "model": "model",
        "instructions": "be brief",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "do the work" }]
            },
            { "type": "compaction_trigger" }
        ],
        "tools": [{ "type": "function", "name": "read" }],
        "tool_choice": "auto",
        "parallel_tool_calls": true,
        "prompt_cache_key": "session-1",
        "text": { "format": { "type": "json_object" } }
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(messages.last().unwrap()["content"], COMPACTION_PROMPT);
    assert!(chat.get("tools").is_none());
    assert!(chat.get("tool_choice").is_none());
    assert!(chat.get("parallel_tool_calls").is_none());
    assert!(chat.get("response_format").is_none());
    // Cache and tier fields are unrelated to tools and stay for prefix reuse.
    assert_eq!(chat["prompt_cache_key"], "session-1");
}

#[test]
fn history_keeps_reasoning_with_the_assistant_turn_that_follows_it() {
    let request = json!({
        "model": "model",
        "input": [
            { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "before call" }] },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "ok"
            },
            { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "after result" }] },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "done" }]
            }
        ]
    });
    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(roles(messages), ["assistant", "tool", "assistant"]);
    assert_eq!(messages[0]["reasoning_content"], "before call");
    assert_eq!(messages[2]["reasoning_content"], "after result");
    assert_eq!(messages[2]["content"], "done");
}

#[test]
fn drops_empty_user_messages_after_compaction() {
    let request = json!({
        "model": "model",
        "input": [
            { "type": "message", "role": "user", "content": [] },
            { "type": "message", "role": "user", "content": "" },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "keep" }]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();

    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[0]["content"], "keep");
}

#[test]
fn coalesces_assistant_text_that_follows_tool_calls_before_their_outputs() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_read",
                "name": "read_file",
                "arguments": "{\"path\":\"README.md\"}"
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Reading the file." }]
            },
            {
                "type": "function_call_output",
                "call_id": "call_read",
                "output": "contents"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool"]);
    assert_eq!(messages[0]["content"], "Reading the file.");
    assert_eq!(messages[0]["tool_calls"][0]["id"], "call_read");
    assert_eq!(messages[1]["tool_call_id"], "call_read");
}

#[test]
fn coalesces_assistant_text_and_tool_calls_from_the_same_turn() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "Applying the patch." }]
            },
            {
                "type": "custom_tool_call",
                "call_id": "call_patch",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch"
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call_patch",
                "output": "ok"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool"]);
    assert_eq!(messages[0]["content"], "Applying the patch.");
    assert_eq!(messages[0]["tool_calls"][0]["id"], "call_patch");
    assert_eq!(messages[1]["tool_call_id"], "call_patch");
}

#[test]
fn falls_back_to_item_id_for_custom_tool_call_history() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch"
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "ctc_1",
                "output": "ok"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool"]);
    assert_eq!(messages[0]["tool_calls"][0]["id"], "ctc_1");
    assert_eq!(messages[1]["tool_call_id"], "ctc_1");
}

#[test]
fn preserves_orphan_tool_output_media_as_user_image() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "function_call_output",
            "id": "fco_image",
            "call_id": null,
            "output": {
                "content": [{
                    "type": "input_image",
                    "image_url": large_image_data_url()
                }]
            }
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["role"], "user");
    let parts = messages[0]["content"].as_array().unwrap();
    assert!(parts.iter().any(|part| part["type"] == "image_url"));
    let text = parts
        .iter()
        .filter_map(|part| part["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!text.contains("base64"), "{text}");
}

#[test]
fn preserves_orphan_tool_output_as_marked_user_message() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call_output",
                "id": "fco_1",
                "call_id": null,
                "output": "receipt"
            },
            { "type": "message", "role": "user", "content": "continue" }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["user", "user"]);
    assert!(messages[0]["content"]
        .as_str()
        .unwrap()
        .contains("[tool_result without a matching tool_call]"));
    assert!(messages[0]["content"].as_str().unwrap().contains("receipt"));
}

#[test]
fn repairs_missing_tool_outputs_in_history() {
    let request = json!({
        "model": "deepseek-v4.1-flash",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": "{\"q\":1}"
            },
            {
                "type": "message",
                "role": "user",
                "content": "continue"
            }
        ],
        "stream": false
    });
    let chat = responses_to_chat(&request, false).unwrap();
    assert_eq!(chat["messages"][0]["role"], "assistant");
    assert_eq!(chat["messages"][1]["role"], "tool");
    assert_eq!(chat["messages"][1]["tool_call_id"], "call_1");
    assert_eq!(chat["messages"][2]["content"], "continue");
}

#[test]
fn collapses_system_messages_while_preserving_user_boundaries() {
    let request = json!({
        "model": "model",
        "instructions": "root",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": "setup"
            },
            {
                "type": "message",
                "role": "user",
                "content": "one"
            },
            {
                "type": "message",
                "role": "developer",
                "content": "new rules"
            },
            {
                "type": "message",
                "role": "user",
                "content": "two"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["system", "user", "user", "user"]);
    assert_eq!(messages[0]["content"], "root\n\nsetup");
    assert_eq!(messages[1]["content"], "one");
    assert_eq!(messages[2]["content"], "new rules");
    assert_eq!(messages[3]["content"], "two");
}

#[test]
fn preserves_apply_patch_line_endings_in_stream_and_history() {
    let patches = [
        "*** Begin Patch\n*** Update File: note.txt\n@@\n-old\n+new\n*** End Patch\n",
        "*** Begin Patch\n*** Update File: tail.txt\n@@\n last\n+end\n*** End of File\n*** End Patch\n",
    ];
    let request = json!({
        "tools": [{
            "type": "custom",
            "name": "apply_patch"
        }]
    });

    for (index, patch) in patches.iter().enumerate() {
        let escaped_patch = serde_json::to_string(patch).unwrap();
        let split = escaped_patch.len() / 2;
        let arguments_left = format!("{{\"input\":{}", &escaped_patch[..split]);
        let arguments_tail = format!("{}}}", &escaped_patch[split..]);
        let mut stream = ResponsesStream::with_shape(
            format!("resp_patch_{index}"),
            "model".to_string(),
            ToolShape::from_request(&request),
        );
        let mut events = stream.push(&json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": format!("call_patch_{index}"),
                        "function": {
                            "name": "apply_patch",
                            "arguments": arguments_left
                        }
                    }]
                },
                "finish_reason": null
            }]
        }));
        events.extend(stream.push(&json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "function": {
                            "arguments": arguments_tail
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        })));
        events.extend(stream.finish());

        let delta = named_events(&events, "response.custom_tool_call_input.delta");
        let done = named_events(&events, "response.custom_tool_call_input.done");
        let item = named_events(&events, "response.output_item.done");
        assert_eq!(delta[0]["delta"], *patch);
        assert_eq!(done[0]["input"], *patch);
        assert_eq!(item[0]["item"]["input"], *patch);

        let output =
            "Exit code: 0\nWall time: 0 seconds\nOutput:\nSuccess. Updated the following files:\nM note.txt\n"
                .to_string();
        let history = json!({
            "input": [{
                "type": "custom_tool_call",
                "call_id": format!("call_patch_{index}"),
                "name": "apply_patch",
                "input": patch
            }, {
                "type": "custom_tool_call_output",
                "call_id": format!("call_patch_{index}"),
                "output": output
            }]
        });
        let chat = responses_to_chat(&history, false).unwrap();
        let tool_call = &chat["messages"][0]["tool_calls"][0];
        let function_arguments: Value =
            serde_json::from_str(tool_call["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(function_arguments["input"], *patch);
        assert_eq!(chat["messages"][1]["content"], output.as_str());
    }
}

#[test]
fn duplicate_argument_repair_is_idempotent() {
    let mut messages = vec![json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call_dup",
            "type": "function",
            "function": {
                "name": "lookup",
                "arguments": "{\"b\":2,\"a\":1,\"b\":3}"
            }
        }]
    })];

    assert_eq!(dedupe_function_call_arguments(&mut messages), 1);
    let once = messages.clone();
    assert_eq!(dedupe_function_call_arguments(&mut messages), 0);
    assert_eq!(messages, once);
}

#[test]
fn repairs_duplicate_function_argument_keys_in_history() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_dup",
                "name": "lookup",
                "arguments": "{\"time\":null,\"meta\":{\"k\":1,\"k\":2},\"items\":[{\"q\":\"a\",\"q\":\"b\"}],\"time\":\"later\"}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_dup",
                "output": "ok"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let arguments = chat["messages"][0]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    let parsed: Value = serde_json::from_str(arguments).unwrap();

    assert_eq!(parsed["time"], "later");
    assert_eq!(parsed["meta"]["k"], 2);
    assert_eq!(parsed["items"][0]["q"], "b");
}

#[test]
fn canonicalizes_valid_function_arguments_in_history() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{ \"b\": { \"z\": 2, \"a\": 1 }, \"a\": [3, { \"y\": 2, \"x\": 1 }] }"
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(
        chat["messages"][0]["tool_calls"][0]["function"]["arguments"],
        "{\"a\":[3,{\"x\":1,\"y\":2}],\"b\":{\"a\":1,\"z\":2}}"
    );
}

#[test]
fn preserves_refusal_content_in_assistant_history() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "refusal", "refusal": "blocked" }]
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    { "type": "output_text", "text": "before " },
                    { "type": "refusal", "refusal": "after" }
                ]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    assert_eq!(chat["messages"][0]["content"], "blocked");
    assert_eq!(chat["messages"][1]["content"], "before after");
}

#[test]
fn synthesized_history_call_ids_do_not_collide_with_explicit_ids() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_local_2",
                "name": "first",
                "arguments": "{}"
            },
            {
                "type": "function_call",
                "name": "second",
                "arguments": "{}"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let calls = chat["messages"][0]["tool_calls"].as_array().unwrap();
    assert_eq!(calls[0]["id"], "call_local_2");
    assert_eq!(calls[1]["id"], "call_local_2_2");
    assert_ne!(calls[0]["id"], calls[1]["id"]);
}
