use super::*;

#[test]
fn tool_call_discards_pending_leading_whitespace_before_later_text() {
    let mut stream = ResponsesStream::new("resp_tool_then_text".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "\n " },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "lookup", "arguments": "{}" }
                }]
            },
            "finish_reason": null
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": "answer" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.output_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(deltas, "answer");
    let completed = terminal_response(&events, "response.completed");
    let text = completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "message")
        .unwrap()["content"][0]["text"]
        .as_str()
        .unwrap();
    assert_eq!(text, "answer");
}

#[test]
fn leading_whitespace_before_tool_call_does_not_create_message_item() {
    let mut stream = ResponsesStream::new("resp_leading_tool".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning_content": "thinking",
                "content": "\n \t"
            },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "lookup", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.output_text.delta"),
        Vec::<Value>::new()
    );
    let completed = terminal_response(&events, "response.completed");
    assert!(completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["type"] != "message"));
}

#[test]
fn drops_tool_controls_when_no_tool_is_sendable() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "tools": [],
        "tool_choice": "required",
        "parallel_tool_calls": true
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert!(chat.get("tool_choice").is_none());
    assert!(chat.get("parallel_tool_calls").is_none());
}

#[test]
fn maps_tool_search_declaration_and_choice_to_proxy_function() {
    let request = json!({
        "model": "model",
        "input": "find tools",
        "tools": [{ "type": "tool_search" }],
        "tool_choice": { "type": "tool_search" }
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(
        chat["tools"][0]["function"]["name"],
        "openai_compat_tool_search"
    );
    assert_eq!(
        chat["tools"][0]["function"]["parameters"]["required"][0],
        "query"
    );
    assert_eq!(
        chat["tool_choice"]["function"]["name"],
        "openai_compat_tool_search"
    );
}

#[test]
fn translates_namespaced_tool_choice_to_flattened_chat_name() {
    let request = json!({
        "model": "model",
        "input": "run",
        "tools": [{
            "type": "namespace",
            "name": "codexui",
            "tools": [{
                "type": "function",
                "name": "get_usage",
                "parameters": { "type": "object", "properties": {} }
            }]
        }],
        "tool_choice": {
            "type": "function",
            "name": "get_usage",
            "namespace": "codexui"
        }
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(
        chat["tool_choice"],
        json!({
            "type": "function",
            "function": { "name": "codexui__get_usage" }
        })
    );
}

#[test]
fn translates_custom_tool_choice_to_chat_function() {
    let request = json!({
        "model": "model",
        "input": "edit the file",
        "tools": [{
            "type": "custom",
            "name": "apply_patch"
        }],
        "tool_choice": {
            "type": "custom",
            "name": "apply_patch"
        }
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(
        chat["tool_choice"],
        json!({
            "type": "function",
            "function": { "name": "apply_patch" }
        })
    );
}

#[test]
fn accepts_nested_function_tool_shape() {
    let request = json!({
        "model": "model",
        "input": "run",
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "nested",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": { "query": { "type": "string" } }
                }
            }
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(chat["tools"][0]["function"]["name"], "lookup");
    assert_eq!(chat["tools"][0]["function"]["description"], "nested");
    assert_eq!(chat["tools"][0]["function"]["strict"], true);
    assert_eq!(
        chat["tools"][0]["function"]["parameters"]["properties"]["query"]["type"],
        "string"
    );
}

#[test]
fn preserves_strict_flag_on_function_tools() {
    let request = json!({
        "model": "model",
        "input": "run",
        "tools": [{
            "type": "function",
            "name": "lookup",
            "strict": true,
            "parameters": {
                "type": "object",
                "properties": { "query": { "type": "string" } }
            }
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(chat["tools"][0]["function"]["strict"], true);
}

#[test]
fn preserves_custom_tool_definition_in_chat_description() {
    let request = json!({
        "model": "model",
        "input": "edit the file",
        "tools": [{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a patch to files.",
            "format": {
                "type": "grammar",
                "syntax": "lark",
                "definition": "start: begin_patch hunk+ end_patch"
            }
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let description = chat["tools"][0]["function"]["description"]
        .as_str()
        .unwrap();

    assert!(description.contains("Apply a patch to files."));
    assert!(description.contains("Original tool definition:"));
    assert!(description.contains("\"format\":"));
    assert!(description.contains("\"syntax\":\"lark\""));
    assert!(description.contains("start: begin_patch hunk+ end_patch"));
    assert!(description.contains("Do not wrap"));
}

#[test]
fn shortens_overlong_namespace_tool_names_and_restores_them() {
    let namespace = "namespace".repeat(6);
    let tool_name = "very_long_tool_name".repeat(4);
    let request = json!({
        "model": "model",
        "input": "run",
        "tools": [{
            "type": "namespace",
            "name": namespace,
            "tools": [{
                "type": "function",
                "name": tool_name,
                "parameters": { "type": "object", "properties": {} }
            }]
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let chat_name = chat["tools"][0]["function"]["name"].as_str().unwrap();

    assert!(chat_name.len() <= 64, "{chat_name}");
    let shape = ToolShape::from_request(&request);
    assert_eq!(
        shape.resolve(chat_name),
        (tool_name.clone(), Some(namespace.clone()))
    );

    let response = chat_to_responses(
        &json!({
            "id": "chatcmpl-long",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call_long",
                        "function": {
                            "name": chat_name,
                            "arguments": "{}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }),
        "model",
        &shape,
    )
    .unwrap();

    assert_eq!(response["output"][0]["name"], tool_name);
    assert_eq!(response["output"][0]["namespace"], namespace);
}

#[test]
fn defers_tool_search_output_to_a_note_after_the_tool_block() {
    let request = json!({
        "input": [
            { "type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "c1", "output": "ok" },
            {
                "type": "tool_search_output",
                "call_id": "search_1",
                "tools": [{
                    "type": "namespace",
                    "name": "ns",
                    "tools": [{ "type": "function", "name": "exec" }]
                }]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool", "user"]);
    let note = messages[2]["content"].as_str().unwrap();
    assert!(note.contains("ns__exec"), "{note}");
    assert_eq!(chat["tools"][0]["function"]["name"], "ns__exec");
}

#[test]
fn lets_top_level_tools_win_over_input_carriers() {
    let request = json!({
        "tools": [{
            "type": "function",
            "name": "read_file",
            "description": "from top level"
        }],
        "input": [{
            "type": "additional_tools",
            "role": "developer",
            "tools": [{
                "type": "function",
                "name": "read_file",
                "description": "from carrier"
            }]
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let tools = chat["tools"].as_array().unwrap();

    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["description"], "from top level");
}

#[test]
fn merges_additional_tools_without_emitting_a_message() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{
                    "type": "function",
                    "name": "read_file",
                    "parameters": { "type": "object", "properties": {} }
                }]
            },
            {
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": "rules" }]
            },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "hi" }]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["system", "user"]);
    assert_eq!(messages[0]["content"], "rules");
    assert_eq!(chat["tools"][0]["function"]["name"], "read_file");
}

#[test]
fn reports_and_drops_hosted_web_search_from_every_tool_carrier() {
    let request = json!({
        "tools": [{
            "type": "web_search",
            "external_web_access": true
        }],
        "input": [{
            "type": "additional_tools",
            "tools": [{
                "type": "web_search",
                "external_web_access": false
            }]
        }, {
            "type": "tool_search_output",
            "tools": [{
                "type": "web_search",
                "external_web_access": true
            }]
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let details = ignored_feature_details(&request);

    assert!(chat["tools"].as_array().is_none_or(Vec::is_empty));
    assert_eq!(
        details
            .iter()
            .filter(|detail| detail.as_str() == "tools.ignored:web_search")
            .count(),
        1,
        "{details:?}"
    );
}

#[test]
fn reports_duplicate_flat_tool_names() {
    let request = json!({
        "tools": [{
            "type": "function",
            "name": "ns__exec"
        }],
        "input": [{
            "type": "additional_tools",
            "role": "developer",
            "tools": [{
                "type": "namespace",
                "name": "ns",
                "tools": [{ "type": "function", "name": "exec" }]
            }]
        }]
    });

    let details = ignored_feature_details(&request);

    assert!(
        details.contains(&"tools.duplicate:ns__exec kept=top dropped=additional_tools".to_string()),
        "{details:?}"
    );
}

#[test]
fn reverse_maps_only_surviving_flat_tool_names() {
    let namespace_first = json!({
        "tools": [{
            "type": "namespace",
            "name": "ns",
            "tools": [{ "type": "function", "name": "exec" }]
        }, {
            "type": "function",
            "name": "ns__exec"
        }]
    });
    let shape = ToolShape::from_request(&namespace_first);
    assert_eq!(
        shape.resolve("ns__exec"),
        ("exec".to_string(), Some("ns".to_string()))
    );

    let function_first = json!({
        "tools": [{
            "type": "function",
            "name": "ns__exec"
        }, {
            "type": "namespace",
            "name": "ns",
            "tools": [{ "type": "function", "name": "exec" }]
        }]
    });
    let shape = ToolShape::from_request(&function_first);
    assert_eq!(shape.resolve("ns__exec"), ("ns__exec".to_string(), None));
}

#[test]
fn keeps_first_declaration_when_flat_tool_names_collide() {
    // `ns` + `exec` and the bare function `ns__exec` flatten to the same Chat
    // name. The first declaration is what the upstream is told about, so the
    // losing one must not reach the tool list.
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": "hi" }]
        }],
        "tools": [{
            "type": "namespace",
            "name": "ns",
            "tools": [{
                "type": "function",
                "name": "exec",
                "description": "from namespace",
                "parameters": {
                    "type": "object",
                    "properties": { "cmd": { "type": "string" } }
                }
            }]
        }, {
            "type": "function",
            "name": "ns__exec",
            "description": "from top level",
            "parameters": { "type": "object", "properties": {} }
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let tools = chat["tools"].as_array().unwrap();

    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], "ns__exec");
    assert_eq!(tools[0]["function"]["description"], "from namespace");
    assert!(tools[0]["function"]["parameters"]["properties"]["cmd"].is_object());
}

#[test]
fn leaves_tool_output_without_media_unchanged() {
    let request = json!({
        "model": "model",
        "input": [
            { "type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "c1", "output": "ok" }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool"]);
    assert_eq!(messages[1]["content"], "ok");
}

#[test]
fn moves_supported_tool_output_file_to_following_user_message() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_file",
                "name": "read_file",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_file",
                "output": {
                    "content": [{
                        "type": "input_file",
                        "filename": "report.pdf",
                        "file_data": "data:application/pdf;base64,AA=="
                    }]
                }
            }
        ]
    });

    let chat =
        responses_to_chat_with_options(&request, false, TranslationOptions::new(true, false))
            .unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool", "user"]);
    assert!(messages[1]["content"].as_str().unwrap().contains("moved"));
    assert!(messages[2]["content"]
        .as_array()
        .unwrap()
        .iter()
        .any(|part| part["type"] == "file"));
}

#[test]
fn extracts_nested_media_from_custom_tool_call_output() {
    let url = large_image_data_url();
    let output = json!({
        "content": [{ "type": "input_image", "image_url": url }]
    })
    .to_string();
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "custom_tool_call",
                "call_id": "call_9",
                "name": "apply_patch",
                "input": "*** Begin Patch"
            },
            { "type": "custom_tool_call_output", "call_id": "call_9", "output": output }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool", "user"]);
    let tool = messages[1]["content"].as_str().unwrap();
    assert!(tool.contains("moved to the following user message"));
    assert!(!tool.contains("base64"));
    assert!(serde_json::from_str::<Value>(tool).is_ok());
    assert_eq!(messages[2]["content"][1]["image_url"]["url"], url);
}

#[test]
fn injects_missing_tool_placeholder_before_media_message() {
    let url = large_image_data_url();
    let request = json!({
        "model": "model",
        "input": [
            { "type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}" },
            { "type": "function_call", "call_id": "c2", "name": "read", "arguments": "{}" },
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": {
                    "content": [{ "type": "input_image", "image_url": url }]
                }
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool", "tool", "user"]);
    assert_eq!(messages[1]["tool_call_id"], "c1");
    assert_eq!(messages[2]["tool_call_id"], "c2");
    assert_eq!(messages[2]["content"], MISSING_TOOL_OUTPUT);
    assert_eq!(messages[3]["content"][1]["type"], "image_url");
}

#[test]
fn keeps_parallel_tool_results_contiguous_around_media() {
    let url = large_image_data_url();
    let request = json!({
        "model": "model",
        "input": [
            { "type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}" },
            { "type": "function_call", "call_id": "c2", "name": "read", "arguments": "{}" },
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": {
                    "content": [{ "type": "input_image", "image_url": url }]
                }
            },
            { "type": "function_call_output", "call_id": "c2", "output": "ok" }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool", "tool", "user"]);
    assert_eq!(messages[1]["tool_call_id"], "c1");
    assert_eq!(messages[2]["tool_call_id"], "c2");
    assert!(messages[3]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("c1"));
}

#[test]
fn moves_tool_output_image_into_following_user_message() {
    let url = large_image_data_url();
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "view_image",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": {
                    "content": [
                        { "type": "input_text", "text": "screenshot" },
                        { "type": "input_image", "image_url": url }
                    ]
                }
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "tool", "user"]);
    let tool = messages[1]["content"].as_str().unwrap();
    assert!(tool.contains("moved to the following user message"));
    assert!(!tool.contains("base64"));
    assert_eq!(messages[2]["content"][0]["type"], "text");
    assert_eq!(messages[2]["content"][1]["type"], "image_url");
    assert_eq!(messages[2]["content"][1]["image_url"]["url"], url);
}

#[test]
fn hosted_items_use_stable_context_blocks_without_chat_tool_calls() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "web_search_call",
                "call_id": "search_1",
                "status": "completed",
                "query": "rust async"
            },
            {
                "type": "computer_call_output",
                "call_id": "computer_1",
                "output": { "screenshot": "data" }
            }
        ],
        "tools": [{ "type": "web_search" }]
    });
    let prepared = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    let chat = prepared.chat();

    assert!(chat.get("tools").is_none());
    assert_eq!(chat["messages"][0]["role"], "user");
    let text = chat["messages"][0]["content"].as_str().unwrap();
    assert!(text.contains("[openai_compat hosted_item type=web_search_call call_id=search_1]"));
    assert!(text.contains("\"call_id\":\"search_1\""));
    assert!(text.contains("[/openai_compat hosted_item]"));
    assert!(chat["messages"][1]["content"]
        .as_str()
        .unwrap()
        .contains("computer_call_output"));
}

#[test]
fn tool_search_argument_deltas_keep_their_kind_and_do_not_render_as_function_calls() {
    let shape = ToolShape::from_request(&json!({
        "tools": [{ "type": "tool_search" }]
    }));
    let chunks = [
        json!({
            "id": "chatcmpl-tool-search-events",
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": 0,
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
                        "function": { "arguments": "models\"}" }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }),
    ];
    let mut normalizer = ChatEventNormalizer::new(
        "resp_tool_search_events".to_string(),
        "model".to_string(),
        shape.clone(),
    );
    let mut events = normalizer.push(&chunks[0]);
    events.extend(normalizer.push(&chunks[1]));
    events.extend(normalizer.finish());

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ToolCallArgumentsDelta {
            kind: ToolCallKind::ToolSearch,
            delta,
            ..
        } if delta.contains("CNB")
    )));

    let mut stream = ResponsesStream::with_shape(
        "resp_tool_search_sse".to_string(),
        "model".to_string(),
        shape,
    );
    let mut sse = stream.push(&chunks[0]);
    sse.extend(stream.push(&chunks[1]));
    sse.extend(stream.finish());
    assert_eq!(
        named_events(&sse, "response.function_call_arguments.delta"),
        Vec::<Value>::new()
    );
    let done = named_events(&sse, "response.output_item.done");
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["item"]["type"], "tool_search_call");
    assert_eq!(
        done[0]["item"]["arguments"],
        json!({ "query": "CNB models" })
    );
}

#[test]
fn appends_multiple_reasoning_items_to_the_following_tool_call() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": "first" }]
            },
            {
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": "second" }]
            },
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
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(messages[0]["reasoning_content"], "first\n\nsecond");
    assert_eq!(messages[0]["tool_calls"][0]["id"], "call_1");
}

#[test]
fn malformed_historical_tool_call_does_not_block_the_next_turn() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_bad",
                "name": "read_file",
                "arguments": "{broken"
            },
            {
                "type": "function_call_output",
                "call_id": "call_bad",
                "output": "parse failed"
            },
            {
                "type": "message",
                "role": "user",
                "content": "continue"
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert_eq!(roles(messages), ["assistant", "user"]);
    assert!(messages[0].get("tool_calls").is_none());
    let context = messages[0]["content"].as_str().unwrap();
    assert!(context.contains("Historical tool call with invalid arguments"));
    assert!(context.contains("{broken"));
    assert!(context.contains("parse failed"));
    assert_eq!(messages[1]["content"], "continue");
}

#[test]
fn truncated_tool_arguments_are_incomplete_not_failed() {
    let mut stream = ResponsesStream::new("resp_truncated".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_cut",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":"
                    }
                }]
            },
            "finish_reason": "length"
        }]
    }));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.function_call_arguments.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    let done = named_events(&events, "response.function_call_arguments.done");
    let incomplete = terminal_response(&events, "response.incomplete");
    assert_eq!(incomplete["response"]["status"], "incomplete");
    assert_eq!(
        incomplete["response"]["output"][0]["arguments"],
        "{\"path\":"
    );
    assert_eq!(deltas, "{\"path\":");
    assert_eq!(done[0]["arguments"], "{\"path\":");
    assert_eq!(
        named_events(&events, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
}

#[test]
fn synthesizes_call_id_when_chat_tool_call_omits_it() {
    let mut stream = ResponsesStream::new("resp_missing_id".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {
                        "name": "read_file",
                        "arguments": "{}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"][0]["call_id"], "call_0");
}

#[test]
fn emits_sparse_tool_index_in_stable_output_order() {
    let mut stream = ResponsesStream::new("resp_sparse".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 2,
                    "id": "call_sparse",
                    "function": {
                        "name": "read_file",
                        "arguments": "{}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    let added = named_events(&events, "response.output_item.added");
    assert_eq!(added.len(), 1);
    assert_eq!(added[0]["output_index"], 0);
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"][0]["call_id"], "call_sparse");
}

#[test]
fn repeated_tool_headers_do_not_erase_restored_namespace() {
    let request = json!({
        "tools": [{
            "type": "namespace",
            "name": "ns",
            "tools": [{
                "type": "function",
                "name": "exec",
                "parameters": { "type": "object", "properties": {} }
            }]
        }]
    });
    let mut stream = ResponsesStream::with_shape(
        "resp_repeated_header".to_string(),
        "model".to_string(),
        ToolShape::from_request(&request),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_exec",
                    "function": {
                        "name": "ns__exec",
                        "arguments": "{"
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
                    "id": "call_exec",
                    "function": {
                        "name": "ns__exec",
                        "arguments": "\"cmd\":\"ls\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let item = &completed["response"]["output"][0];
    assert_eq!(item["name"], "exec");
    assert_eq!(item["namespace"], "ns");
    assert_eq!(item["arguments"], "{\"cmd\":\"ls\"}");
}

#[test]
fn waits_for_late_tool_name_before_emitting_custom_item() {
    let patch = "*** Begin Patch\n*** End Patch";
    let request = json!({
        "tools": [{
            "type": "custom",
            "name": "apply_patch"
        }]
    });
    let mut stream = ResponsesStream::with_shape(
        "resp_late_name".to_string(),
        "model".to_string(),
        ToolShape::from_request(&request),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_late",
                    "function": {
                        "arguments": "{\"input\":\"*** Begin Patch\\n"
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
                        "name": "apply_patch",
                        "arguments": "*** End Patch\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let added = named_events(&events, "response.output_item.added");
    assert_eq!(added.len(), 1);
    assert_eq!(added[0]["item"]["type"], "custom_tool_call");
    assert_eq!(added[0]["item"]["name"], "apply_patch");
    assert_eq!(
        named_events(&events, "response.function_call_arguments.delta"),
        Vec::<serde_json::Value>::new()
    );
    let done = named_events(&events, "response.custom_tool_call_input.done");
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["input"], patch);
}

#[test]
fn maps_empty_custom_tool_arguments_to_empty_input() {
    let request = json!({
        "tools": [{
            "type": "custom",
            "name": "apply_patch"
        }]
    });
    let mut stream = ResponsesStream::with_shape(
        "resp_empty_patch".to_string(),
        "model".to_string(),
        ToolShape::from_request(&request),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_empty",
                    "function": {
                        "name": "apply_patch",
                        "arguments": "{}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.custom_tool_call_input.delta"),
        Vec::<serde_json::Value>::new()
    );
    let done = named_events(&events, "response.custom_tool_call_input.done");
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["input"], "");
    let items = named_events(&events, "response.output_item.done");
    assert_eq!(items[0]["item"]["input"], "");
}

#[test]
fn restores_namespace_and_custom_tools_in_response() {
    let request = json!({
        "tools": [{
            "type": "namespace",
            "name": "codexui",
            "tools": [{ "type": "function", "name": "get_usage" }]
        }, {
            "type": "custom",
            "name": "apply_patch"
        }]
    });
    let shape = ToolShape::from_request(&request);
    let chat = json!({
        "id": "chatcmpl-1",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "done",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "codexui__get_usage",
                        "arguments": "{}"
                    }
                }, {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "apply_patch",
                        "arguments": "{\"input\":\"*** Begin Patch\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15
        }
    });

    let response = chat_to_responses(&chat, "deepseek-v4.1-flash", &shape).unwrap();
    assert_eq!(response["object"], "response");
    assert_eq!(response["output"][0]["content"][0]["text"], "done");
    assert_eq!(response["output"][1]["type"], "function_call");
    assert_eq!(response["output"][1]["name"], "get_usage");
    assert_eq!(response["output"][1]["namespace"], "codexui");
    assert_eq!(response["output"][2]["type"], "custom_tool_call");
    assert_eq!(response["output"][2]["input"], "*** Begin Patch");
    assert_eq!(response["usage"]["input_tokens"], 10);
    assert_eq!(response["usage"]["output_tokens"], 5);
}

#[test]
fn translates_instructions_messages_images_and_tools() {
    let request = json!({
        "model": "deepseek-v4.1-flash",
        "instructions": "Be concise",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_text", "text": "look" },
                { "type": "input_image", "image_url": "https://example.test/a.png", "detail": "high" }
            ]
        }],
        "tools": [{
            "type": "namespace",
            "name": "codexui",
            "tools": [{
                "type": "function",
                "name": "get_usage",
                "description": "usage",
                "parameters": { "type": "object", "properties": {} }
            }]
        }, {
            "type": "custom",
            "name": "apply_patch",
            "description": "FREEFORM patch tool"
        }],
        "max_output_tokens": 123,
        "stream": true
    });

    let chat = responses_to_chat(&request, true).unwrap();
    assert_eq!(chat["messages"][0]["role"], "system");
    assert_eq!(chat["messages"][0]["content"], "Be concise");
    assert_eq!(chat["messages"][1]["content"][1]["type"], "image_url");
    assert_eq!(
        chat["messages"][1]["content"][1]["image_url"]["detail"],
        "high"
    );
    assert_eq!(chat["tools"][0]["function"]["name"], "codexui__get_usage");
    assert_eq!(chat["tools"][1]["function"]["name"], "apply_patch");
    assert_eq!(chat["max_tokens"], 123);
    assert!(chat.get("max_completion_tokens").is_none());
    assert_eq!(chat["stream"], true);
}

#[test]
fn diagnostics_match_between_top_level_and_input_carried_tools() {
    let top_level = json!({
        "model": "model",
        "tools": [{ "type": "web_search" }]
    });
    let carried = json!({
        "model": "model",
        "input": [{
            "type": "additional_tools",
            "role": "developer",
            "tools": [{ "type": "web_search" }]
        }]
    });

    assert_eq!(
        feature_diagnostics(&top_level),
        feature_diagnostics(&carried)
    );
    let top_level_prepared =
        prepare_responses(&top_level, false, TranslationOptions::default()).unwrap();
    let carried_prepared =
        prepare_responses(&carried, false, TranslationOptions::default()).unwrap();
    assert_eq!(
        top_level_prepared.diagnostics(),
        carried_prepared.diagnostics()
    );
    assert!(feature_diagnostics(&top_level).iter().all(|diagnostic| {
        !diagnostic.blocking
            && diagnostic.feature == "hosted:web_search"
            && diagnostic.disposition == FeatureDisposition::Ignored
    }));
}

#[test]
fn rejects_a_function_named_like_the_tool_search_proxy() {
    let request = json!({
        "model": "model",
        "tools": [{
            "type": "function",
            "name": "openai_compat_tool_search",
            "parameters": {"type": "object", "properties": {}}
        }, {
            "type": "tool_search"
        }]
    });

    let error = prepare_responses(&request, true, TranslationOptions::default()).unwrap_err();

    assert!(error.message().contains("conflicts"));
}

#[test]
fn prepared_responses_returns_one_consistent_tool_shape_and_diagnostics() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "developer",
            "content": "rules"
        }],
        "tools": [{
            "type": "namespace",
            "name": "ns",
            "tools": [{ "type": "function", "name": "run" }]
        }, {
            "type": "tool_search"
        }]
    });
    let prepared = prepare_responses(&request, true, TranslationOptions::default()).unwrap();

    assert_eq!(prepared.chat()["stream"], true);
    assert_eq!(prepared.chat()["tools"][0]["function"]["name"], "ns__run");
    assert_eq!(
        prepared.chat()["tools"][1]["function"]["name"],
        "openai_compat_tool_search"
    );
    assert_eq!(prepared.shape().resolve("ns__run").0, "run");
    assert_eq!(prepared.unsupported(), Vec::<&str>::new());
    assert_eq!(prepared.ignored(), Vec::<String>::new());
}
