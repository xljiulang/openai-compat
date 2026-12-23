use super::*;
use crate::error::{normalize_chat_error, normalize_chat_error_text};
use crate::reasoning::reasoning_text;

#[test]
fn cleaner_closure_captures_per_request_state() {
    let replacement = "redacted".to_string();
    let cleaner: ResponseCleaner = Arc::new(move |text: &str| text.replace("secret", &replacement));
    let chat = json!({
        "choices": [{
            "message": { "role": "assistant", "content": "secret text" },
            "finish_reason": "stop"
        }]
    });

    let response = chat_to_responses_with_cleaner(
        &chat,
        "model",
        &ToolShape::default(),
        Some(cleaner.clone()),
    )
    .unwrap();
    assert_eq!(response["output"][0]["content"][0]["text"], "redacted text");

    let mut stream = ResponsesStream::with_shape_and_cleaner(
        "resp_closure".to_string(),
        "model".to_string(),
        ToolShape::default(),
        Some(cleaner),
    );
    let events = stream.push(&json!({
        "choices": [{ "delta": { "content": "secret stream" }, "finish_reason": "stop" }]
    }));
    let joined = String::from_utf8(events.concat()).unwrap();

    assert!(joined.contains("redacted stream"));
    assert!(!joined.contains("secret stream"));
}

#[test]
fn prepared_responses_chat_matches_into_chat() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "tools": [{ "type": "function", "name": "read" }]
    });
    let prepared = prepare_responses(&request, true, TranslationOptions::default()).unwrap();
    let borrowed = prepared.chat().clone();

    assert_eq!(prepared.into_chat(), borrowed);
}

#[test]
fn normalize_chat_error_skips_null_message_fields() {
    let error = normalize_chat_error(Some(&json!({
        "message": null,
        "detail": "bad request"
    })));
    assert_eq!(error.message, "bad request");
}

#[test]
fn whitespace_chunks_after_visible_text_are_preserved() {
    let mut stream = ResponsesStream::new("resp_trailing_text".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "hello" },
            "finish_reason": null
        }]
    }));
    for content in ["\n", " ", "\n"] {
        events.extend(stream.push(&json!({
            "choices": [{
                "delta": { "content": content },
                "finish_reason": null
            }]
        })));
    }
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {},
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.output_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(deltas, "hello\n \n");
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "hello\n \n"
    );
}

#[test]
fn leading_whitespace_is_kept_once_visible_text_starts() {
    let mut stream = ResponsesStream::new("resp_leading_text".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "\n  " },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": "code\n\n" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.output_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(deltas, "\n  code\n\n");
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "\n  code\n\n"
    );
}

#[test]
fn cleaner_whitespace_before_visible_text_does_not_create_message_item() {
    let cleaner: ResponseCleaner = Arc::new(|_| "\n ".to_string());
    let mut stream = ResponsesStream::with_shape_and_cleaner(
        "resp_cleaner_whitespace".to_string(),
        "model".to_string(),
        ToolShape::default(),
        Some(cleaner),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "secret" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.output_text.delta"),
        Vec::<Value>::new()
    );
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"], json!([]));
}

#[test]
fn whitespace_after_inline_reasoning_does_not_create_message_item() {
    let mut stream = ResponsesStream::new("resp_think_tail".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "<think>reasoning</think>\n  " },
            "finish_reason": "stop"
        }]
    }));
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
fn whitespace_only_content_does_not_create_message_item() {
    let mut stream = ResponsesStream::new("resp_whitespace_only".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "\n \t" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.output_text.delta"),
        Vec::<Value>::new()
    );
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"], json!([]));
}

#[test]
fn translates_text_format_json_object_and_omits_text() {
    let object = responses_to_chat(
        &json!({ "input": "hi", "text": { "format": { "type": "json_object" } } }),
        false,
    )
    .unwrap();
    assert_eq!(object["response_format"], json!({ "type": "json_object" }));

    let text = responses_to_chat(
        &json!({ "input": "hi", "text": { "format": { "type": "text" } } }),
        false,
    )
    .unwrap();
    assert!(text.get("response_format").is_none());
}

#[test]
fn prefers_top_level_format_schema() {
    let request = json!({
        "text": { "format": {
            "type": "json_schema",
            "name": "flat_name",
            "schema": { "type": "object", "properties": { "flat": { "type": "string" } } },
            "json_schema": {
                "name": "nested_name",
                "schema": { "type": "object", "properties": { "nested": { "type": "string" } } }
            }
        }}
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let json_schema = &chat["response_format"]["json_schema"];

    assert_eq!(json_schema["name"], "flat_name");
    assert!(json_schema["schema"]["properties"]["flat"].is_object());
    assert!(json_schema["schema"]["properties"]["nested"].is_null());
}

#[test]
fn translates_text_format_json_schema() {
    let request = json!({
        "model": "model",
        "input": "hi",
        "text": { "format": {
            "type": "json_schema",
            "name": "openai_compat_output_schema",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": { "answer": { "type": "string" } }
            }
        }}
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let format = &chat["response_format"];

    assert_eq!(format["type"], "json_schema");
    assert_eq!(format["json_schema"]["name"], "openai_compat_output_schema");
    assert_eq!(format["json_schema"]["strict"], true);
    assert_eq!(
        format["json_schema"]["schema"]["properties"]["answer"]["type"],
        "string"
    );
}

#[test]
fn passes_extended_chat_fields_and_ignores_nulls() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "frequency_penalty": 0.5,
        "logit_bias": { "42": -5 },
        "logprobs": true,
        "metadata": { "trace": "abc" },
        "n": 1,
        "presence_penalty": 0.25,
        "stop": ["DONE"],
        "top_logprobs": 3,
        "user": "user-1",
        "seed": null
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert_eq!(chat["frequency_penalty"], 0.5);
    assert_eq!(chat["logit_bias"]["42"], -5);
    assert_eq!(chat["logprobs"], true);
    assert_eq!(chat["metadata"]["trace"], "abc");
    assert_eq!(chat["n"], 1);
    assert_eq!(chat["presence_penalty"], 0.25);
    assert_eq!(chat["stop"], json!(["DONE"]));
    assert_eq!(chat["top_logprobs"], 3);
    assert_eq!(chat["user"], "user-1");
    assert!(chat.get("seed").is_none());
}

#[test]
fn handled_input_types_stay_in_sync() {
    for name in HANDLED_INPUT_TYPES {
        let request = json!({ "input": [{ "type": name, "role": "user", "content": [] }] });
        let details = ignored_feature_details(&request);

        assert!(
            !details
                .iter()
                .any(|detail| detail == &format!("input.item:{name}")),
            "handled type {name} is reported as dropped: {details:?}"
        );
    }
}

#[test]
fn degrades_unrepresentable_hosted_items_to_text_context() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed"
            },
            {
                "type": "computer_call",
                "call_id": "computer_1",
                "action": { "type": "click" }
            },
            {
                "type": "mcp_call",
                "name": "lookup"
            },
            {
                "type": "local_shell_call",
                "command": ["dir"]
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let text = chat["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("web_search_call"));
    assert!(text.contains("computer_call"));
    assert!(text.contains("mcp_call"));
    assert!(text.contains("local_shell_call"));

    let details = ignored_feature_details(&request);
    assert!(details.contains(&"input.item_degraded:web_search_call".to_string()));
    assert!(!details.contains(&"input.item:web_search_call".to_string()));
}

#[test]
fn reasoning_item_text_prefers_non_blank_content_over_blank_summary() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "reasoning",
            "summary": [{ "type": "summary_text", "text": " " }],
            "content": [{ "type": "reasoning_text", "text": "actual thought" }]
        }, {
            "type": "message",
            "role": "assistant",
            "content": "continue"
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    assert_eq!(chat["messages"][0]["reasoning_content"], "actual thought");

    let blank = json!({
        "model": "model",
        "input": [{
            "type": "reasoning",
            "summary": [{ "type": "summary_text", "text": " " }]
        }, {
            "type": "message",
            "role": "assistant",
            "content": "continue"
        }]
    });
    let chat = responses_to_chat(&blank, false).unwrap();
    assert!(chat["messages"][0].get("reasoning_content").is_none());
}

#[test]
fn reasoning_details_ignores_blank_entries_and_keeps_valid_order() {
    assert_eq!(
        reasoning_text(&json!({
            "reasoning_details": [
                { "text": " " },
                { "text": "first" },
                { "text": "\n" },
                { "text": "second" }
            ]
        }))
        .as_deref(),
        Some("first\n\nsecond")
    );
}

#[test]
fn reads_reasoning_object_and_joins_multiple_details() {
    assert_eq!(
        reasoning_text(&json!({
            "reasoning": { "content": "object content" }
        }))
        .as_deref(),
        Some("object content")
    );
    assert_eq!(
        reasoning_text(&json!({
            "reasoning": { "text": "object text" }
        }))
        .as_deref(),
        Some("object text")
    );
    assert_eq!(
        reasoning_text(&json!({
            "reasoning": { "summary": "object summary" }
        }))
        .as_deref(),
        Some("object summary")
    );
    assert_eq!(
        reasoning_text(&json!({
            "reasoning_details": [
                { "text": "first" },
                { "content": "second" },
                { "summary": "third" }
            ]
        }))
        .as_deref(),
        Some("first\n\nsecond\n\nthird")
    );
}

#[test]
fn reasoning_text_ignores_whitespace_only_sources() {
    for value in [
        json!({ "reasoning_content": " " }),
        json!({ "reasoning_content": "\n\t " }),
        json!({ "reasoning": " \n" }),
        json!({ "reasoning": { "content": "\t" } }),
        json!({ "reasoning": { "text": "  " } }),
        json!({ "reasoning": { "summary": "\n" } }),
        json!({ "reasoning_details": [{ "text": " " }] }),
        json!({ "reasoning_details": [{ "parts": [{ "text": "\n" }] }] }),
    ] {
        assert_eq!(reasoning_text(&value), None, "{value}");
    }
    assert_eq!(
        reasoning_text(&json!({
            "reasoning_content": " ",
            "reasoning_details": [{ "text": "fallback" }]
        }))
        .as_deref(),
        Some("fallback")
    );
    assert_eq!(
        reasoning_text(&json!({
            "reasoning": " ",
            "reasoning_details": [{ "text": "fallback detail" }]
        }))
        .as_deref(),
        Some("fallback detail")
    );
}

#[test]
fn reads_reasoning_from_reasoning_details() {
    assert_eq!(
        reasoning_text(&json!({ "reasoning_details": [{ "text": "think" }] })).as_deref(),
        Some("think")
    );
    assert_eq!(
        reasoning_text(&json!({ "reasoning_details": [{ "summary": "short" }] })).as_deref(),
        Some("short")
    );
    // The explicit field still wins when both are present.
    assert_eq!(
        reasoning_text(&json!({
            "reasoning_content": "primary",
            "reasoning_details": [{ "text": "secondary" }]
        }))
        .as_deref(),
        Some("primary")
    );
}

#[test]
fn hosted_item_order_and_canonical_json_are_stable() {
    let request = json!({
        "model": "model",
        "input": [
            { "type": "local_shell_call", "z": 1, "a": 2 },
            { "type": "mcp_list_tools", "call_id": "mcp_1", "tools": [] },
            { "type": "computer_call", "call_id": "computer_1", "action": "click" }
        ]
    });
    let prepared = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    let messages = prepared.chat()["messages"].as_array().unwrap();
    let text = messages
        .iter()
        .map(|message| message["content"].as_str().unwrap())
        .collect::<Vec<_>>()
        .join("\n");

    assert!(
        text.find("type=local_shell_call").unwrap() < text.find("type=mcp_list_tools").unwrap()
    );
    assert!(text.find("type=mcp_list_tools").unwrap() < text.find("type=computer_call").unwrap());
    assert!(text.contains("{\"a\":2,\"type\":\"local_shell_call\",\"z\":1}"));
}

#[test]
fn push_completion_uses_the_same_event_contract_as_chunk_translation() {
    let chat = json!({
        "id": "chatcmpl-completion-events",
        "model": "model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "hello"
            },
            "finish_reason": "stop"
        }]
    });
    let mut normalizer = ChatEventNormalizer::new(
        "resp_completion_events".into(),
        "model".into(),
        ToolShape::default(),
    );
    let events = normalizer.push_completion(&chat).unwrap();

    assert!(matches!(
        events.first(),
        Some(TranslationEvent::ResponseStarted { .. })
    ));
    assert!(events.iter().any(
        |event| matches!(event, TranslationEvent::TextDelta { delta, .. } if delta == "hello")
    ));
    assert!(events
        .iter()
        .any(|event| matches!(event, TranslationEvent::ResponseCompleted { .. })));
}

#[test]
fn leaves_schema_default_values_untouched() {
    let request = json!({
        "model": "model",
        "tools": [{
            "type": "function",
            "name": "with_default",
            "parameters": {
                "type": "object",
                "properties": {
                    "y": {
                        "type": "object",
                        "default": { "additionalProperties": false, "required": "nope" }
                    }
                }
            }
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let default = &chat["tools"][0]["function"]["parameters"]["properties"]["y"]["default"];

    assert_eq!(default["additionalProperties"], false);
    assert_eq!(default["required"], "nope");
}

#[test]
fn parallel_function_arguments_preserve_per_call_byte_parity() {
    let mut stream = ResponsesStream::new("resp_parallel_raw".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_a",
                    "function": {
                        "name": "read_file",
                        "arguments": "{ \"path\": \"a\""
                    }
                }, {
                    "index": 2,
                    "id": "call_b",
                    "function": {
                        "name": "write_file",
                        "arguments": "{ \"path\": \"b\""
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
                    "function": { "arguments": " }" }
                }, {
                    "index": 2,
                    "function": { "arguments": " }" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let done = named_events(&events, "response.function_call_arguments.done");
    let items = named_events(&events, "response.output_item.done");
    let completed = terminal_response(&events, "response.completed");
    for output_index in 0usize..2 {
        let expected = if output_index == 0 {
            "{ \"path\": \"a\" }"
        } else {
            "{ \"path\": \"b\" }"
        };
        let deltas = named_events(&events, "response.function_call_arguments.delta")
            .into_iter()
            .filter(|event| event["output_index"].as_u64() == Some(output_index as u64))
            .filter_map(|event| event["delta"].as_str().map(str::to_string))
            .collect::<String>();
        assert_eq!(deltas, expected);
        assert_eq!(done[output_index]["arguments"], expected);
        assert_eq!(items[output_index]["item"]["arguments"], expected);
        assert_eq!(
            completed["response"]["output"][output_index]["arguments"],
            expected
        );
    }
}

#[test]
fn keeps_repeated_call_id_without_index_in_one_call() {
    let mut stream = ResponsesStream::new("resp_repeated_id".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "id": "call_a",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":"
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
                    "id": "call_a",
                    "function": {
                        "arguments": "\"a.txt\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let output = completed["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 1);
    assert_eq!(output[0]["call_id"], "call_a");
    assert_eq!(output[0]["arguments"], "{\"path\":\"a.txt\"}");
}

#[test]
fn keeps_parallel_calls_separate_when_chat_index_is_missing() {
    let mut stream = ResponsesStream::new("resp_missing_index".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "id": "call_a",
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\":\"a.txt\"}"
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
                    "id": "call_b",
                    "function": {
                        "name": "write_file",
                        "arguments": "{\"path\":\"b.txt\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let output = completed["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(output[0]["call_id"], "call_a");
    assert_eq!(output[0]["name"], "read_file");
    assert_eq!(output[1]["call_id"], "call_b");
    assert_eq!(output[1]["name"], "write_file");
}

#[test]
fn preserves_completion_metadata_and_incomplete_status() {
    let chat = json!({
        "id": "chatcmpl-meta",
        "created": 42,
        "system_fingerprint": "fp_1",
        "choices": [{
            "message": { "role": "assistant", "content": "partial" },
            "finish_reason": "length"
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["created_at"], 42);
    assert_eq!(response["status"], "incomplete");
    assert_eq!(
        response["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(response["system_fingerprint"], "fp_1");
}

#[test]
fn normalizes_base_resp_and_context_length_errors() {
    let base_resp = normalize_chat_error(Some(&json!({
        "base_resp": {
            "status_code": 2013,
            "status_msg": "invalid params"
        }
    })));
    assert_eq!(base_resp.message, "invalid params");
    assert_eq!(base_resp.code.as_deref(), Some("2013"));

    let context = normalize_chat_error(Some(&json!({
        "detail": "input token count exceeds the maximum number of tokens allowed"
    })));
    assert_eq!(context.code.as_deref(), Some("context_length_exceeded"));

    let standard = normalize_chat_error(Some(&json!({
        "error": {
            "message": "bad input",
            "type": "invalid_request_error",
            "code": "E_BAD",
            "param": "input"
        }
    })));
    assert_eq!(standard.error_type, "invalid_request_error");
    assert_eq!(standard.code.as_deref(), Some("E_BAD"));
    assert_eq!(standard.param.as_deref(), Some("input"));

    let plain = normalize_chat_error_text("plain upstream failure");
    assert_eq!(plain.message, "plain upstream failure");

    let missing = normalize_chat_error(None);
    assert!(missing.message.contains("empty error response"));
}

#[test]
fn preserves_custom_freeform_input_exactly() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "custom_tool_call",
            "call_id": "call_patch",
            "name": "apply_patch",
            "input": "*** Begin Patch\n*** End Patch"
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let arguments = chat["messages"][0]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    let parsed: Value = serde_json::from_str(arguments).unwrap();

    assert_eq!(parsed["input"], "*** Begin Patch\n*** End Patch");
}

#[test]
fn preserves_custom_input_when_well_formed_function_arguments_are_canonicalized() {
    let raw = "{ \"command\": [\"ls\", \"-la\"], \"workdir\": \"/tmp\" }";
    let patch = "*** Begin Patch\n*** Add File: note.txt\n+hello\n*** End Patch";
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_raw",
                "name": "exec_command",
                "arguments": raw
            },
            {
                "type": "custom_tool_call",
                "call_id": "call_patch",
                "name": "apply_patch",
                "input": patch
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let messages = chat["messages"].as_array().unwrap();
    let calls = messages
        .iter()
        .flat_map(|message| {
            message
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
        })
        .collect::<Vec<_>>();

    assert_eq!(
        calls[0]["function"]["arguments"],
        "{\"command\":[\"ls\",\"-la\"],\"workdir\":\"/tmp\"}"
    );
    let custom: Value =
        serde_json::from_str(calls[1]["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(custom["input"], patch);
}

#[test]
fn translated_chat_never_contains_developer_roles() {
    let request = json!({
        "model": "model",
        "instructions": "root",
        "input": [{
            "type": "message",
            "role": "developer",
            "content": "rules"
        }, {
            "type": "message",
            "role": "user",
            "content": "hello"
        }]
    });
    let chat = responses_to_chat(&request, true).unwrap();
    let messages = chat["messages"].as_array().unwrap();

    assert!(messages.iter().all(|message| {
        !message["role"]
            .as_str()
            .is_some_and(|role| role.eq_ignore_ascii_case("developer"))
    }));
    assert_eq!(
        messages
            .iter()
            .filter(|message| message["role"] == "system")
            .count(),
        1
    );
    assert_eq!(messages[0]["content"], "root\n\nrules");
}
