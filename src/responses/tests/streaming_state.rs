use super::*;

#[test]
fn streaming_without_cleaner_preserves_text_output() {
    let mut stream = ResponsesStream::new("resp_no_cleaner".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "ordinary" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": " text" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "ordinary text"
    );
}

#[test]
fn translation_options_gate_stream_usage_and_system_normalization() {
    let request = json!({
        "model": "model",
        "input": [
            { "type": "message", "role": "developer", "content": "setup" },
            { "type": "message", "role": "user", "content": "one" },
            { "type": "message", "role": "developer", "content": "late" },
            { "type": "message", "role": "user", "content": "two" }
        ]
    });

    let default = prepare_responses(&request, true, TranslationOptions::default()).unwrap();
    assert_eq!(
        default.chat()["stream_options"],
        json!({"include_usage": true})
    );
    assert_eq!(
        roles(default.chat()["messages"].as_array().unwrap()),
        ["system", "user", "user", "user"]
    );

    let options = TranslationOptions::default()
        .with_inject_stream_options(false)
        .with_normalize_system_messages(false);
    let prepared = prepare_responses(&request, true, options).unwrap();
    assert!(prepared.chat().get("stream_options").is_none());
    assert_eq!(
        roles(prepared.chat()["messages"].as_array().unwrap()),
        ["system", "user", "system", "user"]
    );

    let explicit = json!({
        "model": "model",
        "input": "hello",
        "stream_options": { "include_usage": false, "foo": 1 }
    });
    let prepared = prepare_responses(
        &explicit,
        true,
        TranslationOptions::default().with_inject_stream_options(false),
    )
    .unwrap();
    assert_eq!(
        prepared.chat()["stream_options"],
        json!({ "include_usage": false, "foo": 1 })
    );
}

#[test]
fn stream_limit_fails_the_response_instead_of_truncating() {
    let mut stream =
        ResponsesStream::new("resp_limit".to_string(), "model".to_string()).with_max_bytes(8);

    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "0123456789" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{ "delta": { "content": "more" }, "finish_reason": "stop" }]
    })));
    events.extend(stream.finish());

    let failed = named_events(&events, "response.failed");
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["response"]["error"]["code"], "response_too_large");
    assert_eq!(
        event_names(&events)
            .iter()
            .filter(|name| matches!(
                name.as_str(),
                "response.completed" | "response.incomplete" | "response.failed"
            ))
            .count(),
        1
    );
}

#[test]
fn malformed_stream_options_is_replaced_with_the_default() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "stream_options": "unexpected"
    });

    let chat = responses_to_chat(&request, true).unwrap();

    assert_eq!(chat["stream_options"], json!({ "include_usage": true }));
}

#[test]
fn downstream_stream_options_keys_survive_with_usage_added() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "stream_options": { "foo": 1 }
    });

    let chat = responses_to_chat(&request, true).unwrap();

    assert_eq!(
        chat["stream_options"],
        json!({ "foo": 1, "include_usage": true })
    );
}

#[test]
fn downstream_include_usage_choice_is_preserved() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "stream_options": { "include_usage": false }
    });

    let chat = responses_to_chat(&request, true).unwrap();

    assert_eq!(chat["stream_options"], json!({ "include_usage": false }));
}

#[test]
fn non_streaming_request_omits_stream_options() {
    let request = json!({ "model": "model", "input": "hello" });

    let chat = responses_to_chat(&request, false).unwrap();

    assert!(chat.get("stream_options").is_none());
}

#[test]
fn streaming_request_declares_usage_by_default() {
    let request = json!({ "model": "model", "input": "hello" });

    let chat = responses_to_chat(&request, true).unwrap();

    assert_eq!(chat["stream"], true);
    assert_eq!(chat["stream_options"], json!({ "include_usage": true }));
}

#[test]
fn non_stream_tool_calls_validate_names_and_synthesize_ids() {
    let missing_name = json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{ "function": { "arguments": "{}" } }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let error = chat_to_responses(&missing_name, "model", &ToolShape::default()).unwrap_err();
    assert_eq!(error.code(), "upstream_tool_call_dropped");

    let missing_id = json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{ "function": { "name": "read_file", "arguments": "{}" } }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let response = chat_to_responses(&missing_id, "model", &ToolShape::default()).unwrap();
    assert_eq!(response["output"][0]["call_id"], "call_0");
}

#[test]
fn tool_search_string_arguments_match_between_streaming_and_non_streaming() {
    let shape = ToolShape::from_request(&json!({
        "tools": [{ "type": "tool_search" }]
    }));
    let chat = json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_search",
                    "function": {
                        "name": "openai_compat_tool_search",
                        "arguments": "mail"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let response = chat_to_responses(&chat, "model", &shape).unwrap();
    assert_eq!(response["output"][0]["arguments"]["query"], "mail");

    let mut stream =
        ResponsesStream::with_shape("resp_search".to_string(), "model".to_string(), shape);
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_search",
                    "function": {
                        "name": "openai_compat_tool_search",
                        "arguments": "mail"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["arguments"]["query"],
        "mail"
    );
}

#[test]
fn stream_budget_covers_pending_reasoning_and_tool_metadata() {
    let mut stream =
        ResponsesStream::new("resp_budget".to_string(), "model".to_string()).with_max_bytes(8);
    let events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "          " },
            "finish_reason": null
        }]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );

    let mut stream =
        ResponsesStream::new("resp_budget_tool".to_string(), "model".to_string()).with_max_bytes(8);
    let events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_big",
                    "function": { "name": "read_file", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );

    let mut stream = ResponsesStream::new("resp_budget_extra".to_string(), "model".to_string())
        .with_max_bytes(24);
    let events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "i",
                    "extra_content": { "blob": "x".repeat(128) },
                    "function": { "name": "a", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );

    let mut stream =
        ResponsesStream::new("resp_budget_zero".to_string(), "model".to_string()).with_max_bytes(0);
    let events = stream.push(&json!({
        "choices": [{ "delta": { "content": "x" }, "finish_reason": "stop" }]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );
}

#[test]
fn error_chunk_terminates_stream_and_blocks_later_chunks() {
    let mut stream = ResponsesStream::new("resp_error_terminal".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "error": { "message": "upstream failed", "type": "server_error" }
    }));
    assert_eq!(named_events(&events, "response.failed").len(), 1);
    assert_eq!(
        stream.push(&json!({"choices":[{"delta":{"content":"late"},"finish_reason":"stop"}]})),
        Vec::<Bytes>::new()
    );
    events.extend(stream.finish());
    assert_eq!(named_events(&events, "response.failed").len(), 1);
}

#[test]
fn empty_legacy_function_call_placeholder_does_not_fail_completed_stream() {
    let mut stream = ResponsesStream::new("resp_empty_legacy".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "content": "planned",
                "reasoning_content": "",
                "function_call": {
                    "name": "",
                    "arguments": ""
                },
                "tool_calls": []
            },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "planned"
    );
    assert!(completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["type"] != "function_call"));
    assert_eq!(
        named_events(&events, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
}

#[test]
fn streaming_legacy_function_call_completes() {
    let mut stream = ResponsesStream::new("resp_legacy".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "function_call": {
                    "name": "read_file",
                    "arguments": "{\"path\":\"README.md\"}"
                }
            },
            "finish_reason": "function_call"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"][0]["type"], "function_call");
    assert_eq!(completed["response"]["output"][0]["name"], "read_file");
}

#[test]
fn streaming_refusal_is_translated_to_refusal_events() {
    let mut stream = ResponsesStream::new("resp_refusal".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "refusal": "blocked" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.refusal.delta")[0]["delta"],
        "blocked"
    );
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["type"],
        "refusal"
    );
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["refusal"],
        "blocked"
    );
}

#[test]
fn pending_leading_whitespace_is_accounted_by_the_stream_budget() {
    let cleaner: ResponseCleaner = Arc::new(|_| "   ".to_string());
    let mut stream = ResponsesStream::with_shape_and_cleaner(
        "resp_pending_budget".to_string(),
        "model".to_string(),
        ToolShape::default(),
        Some(cleaner),
    )
    .with_max_bytes(4);
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "first" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": "second" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let failed = terminal_response(&events, "response.failed");
    assert_eq!(failed["response"]["error"]["code"], "response_too_large");
    assert_eq!(
        named_events(&events, "response.output_text.delta"),
        Vec::<Value>::new()
    );
}

#[test]
fn streaming_preserves_whitespace_chunks_and_cleans_after_think_split() {
    let cleaner: ResponseCleaner = Arc::new(|text: &str| text.replace("secret", "redacted"));
    let mut stream = ResponsesStream::with_shape_and_cleaner(
        "resp_whitespace".to_string(),
        "model".to_string(),
        ToolShape::default(),
        Some(cleaner),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "hello" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": " " },
            "finish_reason": null
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": "world" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "hello world"
    );

    let cleaner: ResponseCleaner = Arc::new(|text: &str| text.replace("secret", "redacted"));
    let mut stream = ResponsesStream::with_shape_and_cleaner(
        "resp_clean_order".to_string(),
        "model".to_string(),
        ToolShape::default(),
        Some(cleaner),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "<think>secret reasoning</think>\nsecret answer" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["summary"][0]["text"],
        "secret reasoning"
    );
    assert_eq!(
        completed["response"]["output"][1]["content"][0]["text"],
        "redacted answer"
    );
}

#[test]
fn restores_tool_search_call_in_streaming_and_non_streaming_responses() {
    let request = json!({
        "tools": [{ "type": "tool_search" }]
    });
    let shape = ToolShape::from_request(&request);
    let chat = json!({
        "id": "chatcmpl-search",
        "choices": [{
            "message": {
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_search",
                    "type": "function",
                    "function": {
                        "name": "openai_compat_tool_search",
                        "arguments": "{\"query\":\"mail\",\"limit\":10}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let response = chat_to_responses(&chat, "model", &shape).unwrap();
    assert_eq!(response["output"][0]["type"], "tool_search_call");
    assert_eq!(response["output"][0]["arguments"]["query"], "mail");
    assert_eq!(response["output"][0]["arguments"]["limit"], 10);

    let mut stream =
        ResponsesStream::with_shape("resp_search".to_string(), "model".to_string(), shape);
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_search",
                    "function": {
                        "name": "openai_compat_tool_search",
                        "arguments": "{\"query\":\"mail\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["type"],
        "tool_search_call"
    );
    assert_eq!(
        completed["response"]["output"][0]["arguments"]["query"],
        "mail"
    );
}

#[test]
fn stream_does_not_emit_empty_reasoning_item_when_only_blank_chunks_arrive() {
    let mut stream = ResponsesStream::new("resp_blank_part".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": " " },
            "finish_reason": null
        }]
    }));
    events.extend(stream.finish());

    let joined = String::from_utf8(events.concat()).unwrap();
    assert!(!joined.contains("response.reasoning_summary_part.added"));
    assert!(!joined.contains("response.reasoning_summary_text.done"));
    assert!(!joined.contains("\"type\":\"reasoning\""));
}

#[test]
fn stream_finishes_open_reasoning_before_incomplete_terminal() {
    let mut stream = ResponsesStream::new("resp_missing_finish".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "partial thought" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.finish());

    let incomplete = terminal_response(&events, "response.incomplete");
    assert_eq!(incomplete["response"]["output"][0]["type"], "reasoning");
    assert_eq!(
        incomplete["response"]["output"][0]["summary"][0]["text"],
        "partial thought"
    );
}

#[test]
fn stream_closes_same_delta_reasoning_before_tool_item_done() {
    let mut stream = ResponsesStream::new("resp_same_delta".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning_content": "use a tool",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "read_file", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    let names = event_names(&events);
    let first_reasoning_done = names
        .iter()
        .position(|name| name == "response.reasoning_summary_text.done")
        .unwrap();
    let first_tool_done = names
        .iter()
        .position(|name| name == "response.output_item.done")
        .unwrap();
    assert!(first_reasoning_done < first_tool_done);
    assert!(
        named_events(&events, "response.reasoning_summary_text.delta")[0]["delta"]
            .as_str()
            .unwrap()
            .contains("use a tool")
    );
}

#[test]
fn stream_keeps_late_tool_identity_for_finish() {
    let mut stream = ResponsesStream::new("resp_late_identity".to_string(), "model".to_string());
    let first = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    assert_eq!(
        named_events(&first, "response.output_item.done"),
        Vec::<serde_json::Value>::new()
    );
    let mut events = first;
    events.extend(stream.finish());
    let failed = terminal_response(&events, "response.failed");
    assert_eq!(
        failed["response"]["error"]["code"],
        "upstream_tool_call_dropped"
    );
}

#[test]
fn stream_does_not_publish_empty_shell_tool_calls() {
    let mut stream = ResponsesStream::new("resp_empty_shell".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 3,
                    "function": { "arguments": "" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    let output = terminal_response(&events, "response.failed")["response"]["output"]
        .as_array()
        .unwrap()
        .clone();
    assert_eq!(output, Vec::<serde_json::Value>::new());
    assert_eq!(
        named_events(&events, "response.output_item.done"),
        Vec::<serde_json::Value>::new()
    );
}

#[test]
fn stream_keeps_different_named_calls_without_index_separate() {
    let mut stream = ResponsesStream::new("resp_parallel_names".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "function": {
                        "name": "read_file",
                        "arguments": "{}"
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
                        "arguments": "{}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let calls = completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "function_call")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["call_id"], "call_0");
    assert_eq!(calls[0]["name"], "read_file");
    assert_eq!(calls[1]["call_id"], "call_b");
    assert_eq!(calls[1]["name"], "write_file");
}

#[test]
fn stream_reuses_named_call_when_id_arrives_without_index() {
    let mut stream = ResponsesStream::new("resp_late_id".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "function": {
                        "name": "read_file",
                        "arguments": "{}"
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
                    "id": "call_late",
                    "function": { "arguments": "" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let calls = completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "function_call")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["call_id"], "call_late");
    assert_eq!(calls[0]["name"], "read_file");
    assert_eq!(calls[0]["arguments"], "{}");
}

#[test]
fn stream_reuses_call_identity_when_a_late_index_changes() {
    let mut stream = ResponsesStream::new("resp_moved_index".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "id": "call_1",
                    "function": { "name": "read_file", "arguments": "{\"path\":" }
                }]
            },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 4,
                    "id": "call_1",
                    "function": { "arguments": "\"a.txt\"}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let calls = completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "function_call")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["arguments"], "{\"path\":\"a.txt\"}");
}

#[test]
fn stream_does_not_complete_the_same_tool_call_twice() {
    let mut stream = ResponsesStream::new("resp_duplicate_done".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "read_file", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "read_file", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let items = named_events(&events, "response.output_item.done");
    let calls = items
        .iter()
        .filter(|event| event["item"]["type"] == "function_call")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 1);
    assert_eq!(
        terminal_response(&events, "response.completed")["response"]["output"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|item| item["type"] == "function_call")
            .count(),
        1
    );
}

#[test]
fn stream_completes_tool_calls_before_later_reasoning() {
    let mut stream =
        ResponsesStream::new("resp_tool_then_reasoning".to_string(), "model".to_string());
    let first = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "read_file", "arguments": "{\"path\":\"a\"}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    let call_done = named_events(&first, "response.output_item.done");
    assert_eq!(call_done.len(), 1);
    assert_eq!(call_done[0]["item"]["type"], "function_call");
    assert_eq!(call_done[0]["item"]["call_id"], "call_1");
}

#[test]
fn stream_separates_reasoning_after_a_completed_tool_call() {
    let mut stream = ResponsesStream::new("resp_two_turns".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "first thought" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "read_file", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "second thought" },
            "finish_reason": null
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": "done" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let output = terminal_response(&events, "response.completed")["response"]["output"]
        .as_array()
        .unwrap()
        .clone();
    let kinds = output
        .iter()
        .map(|item| item["type"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        kinds,
        ["reasoning", "function_call", "reasoning", "message"]
    );
    assert_eq!(output[0]["summary"][0]["text"], "first thought");
    assert_eq!(output[2]["summary"][0]["text"], "second thought");

    let names = event_names(&events);
    let first_done = names
        .iter()
        .position(|name| name == "response.output_item.done")
        .unwrap();
    let added_positions = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.as_str() == "response.output_item.added")
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    assert_eq!(added_positions.len(), 4);
    assert!(added_positions[1] < first_done);
    assert!(first_done < added_positions[2]);
}

#[test]
fn stream_merges_reasoning_source_switch_within_one_item() {
    let mut stream = ResponsesStream::new("resp_source_switch".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "primary " },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_details": [{ "text": "fallback" }] },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let reasoning: Vec<_> = completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "reasoning")
        .collect();
    assert_eq!(reasoning.len(), 1);
    assert_eq!(reasoning[0]["summary"][0]["text"], "primary fallback");
    let deltas = named_events(&events, "response.reasoning_summary_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    let done = named_events(&events, "response.reasoning_summary_text.done");
    assert_eq!(deltas, "primary fallback");
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["text"], "primary fallback");
}

#[test]
fn stream_preserves_interior_blank_reasoning_after_valid_start() {
    let mut stream = ResponsesStream::new("resp_interior_blank".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "start" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "\n\n" },
            "finish_reason": null
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "end" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.reasoning_summary_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    let done = named_events(&events, "response.reasoning_summary_text.done");
    assert_eq!(deltas, "start\n\nend");
    assert_eq!(done[0]["text"], "start\n\nend");
}

#[test]
fn non_stream_ignores_whitespace_only_reasoning() {
    let chat = json!({
        "id": "chatcmpl-blank",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "done",
                "reasoning_content": " \n"
            },
            "finish_reason": "stop"
        }]
    });
    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();
    assert!(response["output"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["type"] != "reasoning"));
}

#[test]
fn non_stream_message_reads_reasoning_details() {
    let chat = json!({
        "id": "chatcmpl-1",
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "done",
                "reasoning_details": [{ "text": "because" }]
            }
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["output"][0]["type"], "reasoning");
    assert_eq!(response["output"][0]["summary"][0]["text"], "because");
}

#[test]
fn stream_reasoning_blank_source_switch_emits_only_non_blank_values() {
    let mut stream = ResponsesStream::new("resp_blank_switch".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": " " },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_details": [{ "text": "valid" }] },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.reasoning_summary_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(deltas, " valid");
}

#[test]
fn stream_preserves_leading_and_interior_reasoning_whitespace_after_valid_start() {
    let mut stream = ResponsesStream::new("resp_padded_think".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": " \n" },
            "finish_reason": null
        }]
    }));
    assert_eq!(
        named_events(&events, "response.reasoning_summary_part.added"),
        Vec::<serde_json::Value>::new()
    );
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "thinking" },
            "finish_reason": null
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "\n\n" },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    let delta = named_events(&events, "response.reasoning_summary_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(delta, " \nthinking\n\n");
}

#[test]
fn non_stream_ignores_whitespace_only_inline_think() {
    let chat = json!({
        "id": "chatcmpl-blank-inline",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "<thinking>\n \t</thinking>\nanswer"
            },
            "finish_reason": "stop"
        }]
    });
    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();
    assert_eq!(response["output"].as_array().unwrap().len(), 1);
    assert_eq!(response["output"][0]["type"], "message");
    assert_eq!(response["output"][0]["content"][0]["text"], "answer");
}

#[test]
fn stream_ignores_whitespace_only_inline_think() {
    let mut stream = ResponsesStream::new("resp_blank_inline".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "<think> \n\t </think>\nanswer" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.reasoning_summary_part.added"),
        Vec::<serde_json::Value>::new()
    );
    assert_eq!(
        named_events(&events, "response.reasoning_summary_text.delta"),
        Vec::<serde_json::Value>::new()
    );
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"][0]["type"], "message");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "answer"
    );
}

#[test]
fn stream_ignores_whitespace_only_reasoning() {
    let mut stream = ResponsesStream::new("resp_blank_think".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": " " },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "reasoning_content": "\n\t " },
            "finish_reason": "stop"
        }]
    })));
    events.extend(stream.finish());

    assert_eq!(
        named_events(&events, "response.reasoning_summary_part.added"),
        Vec::<serde_json::Value>::new()
    );
    assert_eq!(
        named_events(&events, "response.reasoning_summary_text.delta"),
        Vec::<serde_json::Value>::new()
    );
    assert_eq!(
        named_events(&events, "response.reasoning_summary_text.done"),
        Vec::<serde_json::Value>::new()
    );
    let completed = terminal_response(&events, "response.completed");
    assert!(completed["response"]["output"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["type"] != "reasoning"));
}

#[test]
fn stream_reasoning_uses_fallback_when_preferred_field_is_blank() {
    let mut stream = ResponsesStream::new("resp_fallback_think".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning": " ",
                "reasoning_details": [{ "text": "fallback detail" }]
            },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let delta = named_events(&events, "response.reasoning_summary_text.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(delta, "fallback detail");
}

#[test]
fn sse_renderer_uses_structured_failure_fields() {
    let mut stream = ResponsesStream::new("resp_failure_sse".into(), "model".into());
    let events = stream.fail("upstream_code", "upstream message");
    let body = events
        .iter()
        .map(|event| String::from_utf8_lossy(event))
        .collect::<String>();

    assert!(body.contains("event: response.failed"));
    assert!(body.contains("\"code\":\"upstream_code\""));
    assert!(body.contains("\"message\":\"upstream message\""));
    assert!(body.contains("\"retryable\":false"));
}

#[test]
fn collector_returns_the_original_structured_failure() {
    let error = crate::error::CompatError::new(
        crate::error::ErrorKind::Upstream,
        "upstream_code",
        "upstream_type",
        "upstream message",
    )
    .with_param("tools")
    .with_retryable(true);
    let mut collector = ResponsesResponseCollector::new();
    collector.push(&TranslationEvent::ResponseFailed {
        response: json!({
            "id": "resp_failure",
            "status": "failed",
            "output": [],
            "error": null
        }),
        error: error.clone(),
    });

    let actual = collector.finish().unwrap_err();
    assert_eq!(actual, error);
}

#[test]
fn failed_terminal_carries_structured_compat_error() {
    let mut normalizer = ChatEventNormalizer::new(
        "resp_failed_event".into(),
        "model".into(),
        ToolShape::default(),
    );
    let events = normalizer.fail("bad_upstream", "bad params");

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseFailed { error, .. }
            if error.code() == "bad_upstream"
                && error.error_type() == "upstream_error"
                && error.message() == "bad params"
    )));
}

#[test]
fn incomplete_terminal_is_a_distinct_event_with_a_reason() {
    let mut normalizer = ChatEventNormalizer::new(
        "resp_incomplete_event".into(),
        "model".into(),
        ToolShape::default(),
    );
    let events = {
        let mut events = normalizer.push(&json!({
            "choices": [{
                "index": 0,
                "delta": { "content": "partial" },
                "finish_reason": null
            }]
        }));
        events.extend(normalizer.finish());
        events
    };

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseIncomplete { reason, response }
            if reason == "max_output_tokens" && response["status"] == "incomplete"
    )));
    assert!(!events
        .iter()
        .any(|event| matches!(event, TranslationEvent::ResponseCompleted { .. })));
}

#[test]
fn sse_renderer_and_event_normalizer_share_the_same_terminal_response() {
    let chunk = json!({
        "id": "chatcmpl-parity",
        "model": "model",
        "choices": [{
            "index": 0,
            "delta": { "content": "hello" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2
        }
    });
    let mut normalizer =
        ChatEventNormalizer::new("resp_parity".into(), "model".into(), ToolShape::default());
    let mut events = normalizer.push(&chunk);
    events.extend(normalizer.finish());

    let mut stream = ResponsesStream::new("resp_parity".into(), "model".into());
    let mut sse = stream.push(&chunk);
    sse.extend(stream.finish());
    let sse_text = sse
        .iter()
        .map(|event| String::from_utf8_lossy(event))
        .collect::<String>();

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseCompleted { response }
            if response["usage"]["total_tokens"] == 2
    )));
    assert!(sse_text.contains("event: response.output_text.delta"));
    assert!(sse_text.contains("event: response.completed"));
    assert!(sse_text.contains("\"total_tokens\":2"));
}

#[test]
fn normalizer_emits_one_failed_terminal_and_ignores_late_chunks() {
    let mut normalizer = ChatEventNormalizer::new(
        "resp_failure_events".to_string(),
        "model".to_string(),
        ToolShape::default(),
    );
    let first = normalizer.fail("upstream_network_error", "connection reset");
    assert!(first
        .iter()
        .any(|event| matches!(event, TranslationEvent::ResponseFailed { .. })));
    assert_eq!(
        normalizer.push(&json!({
            "choices": [{
                "index": 0,
                "delta": { "content": "late" },
                "finish_reason": "stop"
            }]
        })),
        Vec::new()
    );
    assert_eq!(normalizer.finish(), Vec::new());
}

#[test]
fn state_machine_keeps_terminal_response_in_typed_semantic_event() {
    let mut state = super::super::state::StateMachine::new(
        "resp_typed_terminal".to_string(),
        "model".to_string(),
        ToolShape::default(),
        None,
    );
    let events = state.push(&json!({
        "choices": [{
            "index": 0,
            "delta": { "content": "hello" },
            "finish_reason": "stop"
        }]
    }));
    let mut events = events;
    events.extend(state.finish());

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseCompleted { response }
            if response["status"] == "completed"
    )));
}

#[test]
fn state_machine_emits_one_metadata_event_for_response_start() {
    let mut state = super::super::state::StateMachine::new(
        "resp_single_start".to_string(),
        "model".to_string(),
        ToolShape::default(),
        None,
    );
    let events = state.push(&json!({
        "choices": [{
            "index": 0,
            "delta": { "content": "hello" }
        }]
    }));

    let starts = events
        .iter()
        .filter(|event| matches!(event, TranslationEvent::ResponseStarted { .. }))
        .count();
    assert_eq!(starts, 1);
}

#[test]
fn state_machine_keeps_hot_tool_delta_in_typed_semantic_event() {
    let mut state = super::super::state::StateMachine::new(
        "resp_typed_tool".to_string(),
        "model".to_string(),
        ToolShape::default(),
        None,
    );
    let events = state.push(&json!({
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_typed",
                    "function": {
                        "name": "read",
                        "arguments": "{\"path\":"
                    }
                }]
            }
        }]
    }));

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ToolCallArgumentsDelta {
            delta,
            ..
        } if delta == "{\"path\":"
    )));
}

#[test]
fn state_machine_keeps_hot_text_delta_in_typed_semantic_event() {
    let mut state = super::super::state::StateMachine::new(
        "resp_typed_text".to_string(),
        "model".to_string(),
        ToolShape::default(),
        None,
    );
    let events = state.push(&json!({
        "choices": [{
            "index": 0,
            "delta": { "content": "hello" }
        }]
    }));

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::TextDelta {
            delta,
            ..
        } if delta == "hello"
    )));
}

#[test]
fn normalizer_keeps_tool_identity_and_raw_argument_deltas() {
    let shape = ToolShape::from_request(&json!({
        "tools": [{
            "type": "namespace",
            "name": "fs",
            "tools": [{ "type": "function", "name": "read" }]
        }]
    }));
    let mut normalizer =
        ChatEventNormalizer::new("resp_tool_events".to_string(), "model".to_string(), shape);
    let mut events = normalizer.push(&json!({
        "id": "chatcmpl-tool-events",
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call-1",
                    "function": {
                        "name": "fs__read",
                        "arguments": "{\"path\":"
                    }
                }]
            }
        }]
    }));
    events.extend(normalizer.push(&json!({
        "choices": [{
            "index": 0,
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": "\"a.txt\"}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(normalizer.finish());

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ToolCallStarted {
            raw_name,
            call_id,
            name,
            namespace: Some(namespace),
            ..
        } if call_id == "call-1"
            && raw_name == "fs__read"
            && name == "read"
            && namespace == "fs"
    )));
    let arguments = events
        .iter()
        .filter_map(|event| match event {
            TranslationEvent::ToolCallArgumentsDelta { delta, .. } => Some(delta.as_str()),
            _ => None,
        })
        .collect::<String>();
    assert_eq!(arguments, "{\"path\":\"a.txt\"}");
}

#[test]
fn event_collector_matches_non_streaming_response_shape() {
    let chat = json!({
        "id": "chatcmpl-collected",
        "created": 42,
        "model": "model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "hello" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "total_tokens": 3
        }
    });
    let events = chat_to_events(&chat, "model", &ToolShape::default(), None).unwrap();
    let mut collector = ResponsesResponseCollector::new();
    for event in &events {
        collector.push(event);
    }
    let response = collector.finish().unwrap();

    assert_eq!(response["status"], "completed");
    assert_eq!(response["output"][0]["type"], "message");
    assert_eq!(response["output"][0]["content"][0]["text"], "hello");
    assert_eq!(response["usage"]["total_tokens"], 3);
}

#[test]
fn normalizer_exposes_semantic_events_for_text_and_completion() {
    let mut normalizer = ChatEventNormalizer::new(
        "resp_events".to_string(),
        "model".to_string(),
        ToolShape::default(),
    );
    let mut events = normalizer.push(&json!({
        "id": "chatcmpl-events",
        "model": "model",
        "choices": [{
            "index": 0,
            "delta": { "content": "hello" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "total_tokens": 3
        }
    }));
    events.extend(normalizer.finish());

    assert!(matches!(
        events.first(),
        Some(TranslationEvent::ResponseStarted { .. })
    ));
    assert!(events.iter().any(
        |event| matches!(event, TranslationEvent::TextDelta { delta, .. } if delta == "hello")
    ));
    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseCompleted { response }
            if response["status"] == "completed"
    )));
}

#[test]
fn usage_defaults_to_zero_when_upstream_omits_it() {
    let zero = json!({
        "input_tokens": 0,
        "input_tokens_details": { "cached_tokens": 0 },
        "output_tokens": 0,
        "total_tokens": 0,
        "output_tokens_details": { "reasoning_tokens": 0 }
    });

    assert_eq!(usage_to_responses(None), zero);
    assert_eq!(usage_to_responses(Some(&json!({}))), zero);
    assert_eq!(usage_to_responses(Some(&json!("oops"))), zero);
}

#[test]
fn normalizes_tool_parameters_for_strict_upstreams() {
    let request = json!({
        "model": "model",
        "tools": [
            { "type": "function", "name": "no_parameters" },
            { "type": "function", "name": "null_parameters", "parameters": null },
            {
                "type": "function",
                "name": "array_root",
                "parameters": { "type": "array", "items": { "type": "string" } }
            },
            {
                "type": "function",
                "name": "bad_required",
                "parameters": { "type": "object", "properties": {}, "required": "name" }
            },
            {
                "type": "function",
                "name": "closed_nested",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "inner": { "type": "object", "additionalProperties": false }
                    }
                }
            }
        ]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let tools = chat["tools"].as_array().unwrap();

    let empty_schema = json!({ "type": "object", "properties": {} });
    assert_eq!(tools[0]["function"]["parameters"], empty_schema);
    assert_eq!(tools[1]["function"]["parameters"], empty_schema);
    assert_eq!(tools[2]["function"]["parameters"]["type"], "object");
    assert_eq!(
        tools[2]["function"]["parameters"]["items"]["type"],
        "string"
    );
    assert_eq!(tools[3]["function"]["parameters"]["required"], json!([]));
    assert_eq!(
        tools[4]["function"]["parameters"]["properties"]["inner"]["required"],
        json!([])
    );
}

#[test]
fn malformed_stream_tool_arguments_fail_the_response() {
    let mut stream = ResponsesStream::new("resp_bad".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_bad",
                    "function": { "name": "lookup", "arguments": "{" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());
    let joined = String::from_utf8(events.concat()).unwrap();
    assert!(joined.contains("event: response.failed"));
    assert!(!joined.contains("event: response.completed"));
    assert!(joined.contains("malformed_tool_call_arguments"));
}

#[test]
fn stream_content_filter_is_incomplete() {
    let mut stream = ResponsesStream::new("resp_filtered".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "partial" },
            "finish_reason": "content_filter"
        }]
    }));
    events.extend(stream.finish());

    let incomplete = terminal_response(&events, "response.incomplete");
    assert_eq!(incomplete["response"]["status"], "incomplete");
    assert_eq!(
        incomplete["response"]["incomplete_details"]["reason"],
        "content_filter"
    );
}

#[test]
fn stream_done_without_finish_reason_or_output_fails() {
    let mut stream = ResponsesStream::new("resp_empty".to_string(), "model".to_string());
    let events = stream.finish();

    let failed = terminal_response(&events, "response.failed");
    assert_eq!(failed["response"]["status"], "failed");
    assert_eq!(failed["response"]["error"]["code"], "incomplete_stream");
    assert_eq!(
        named_events(&events, "response.completed"),
        Vec::<serde_json::Value>::new()
    );
}

#[test]
fn stream_done_without_finish_reason_and_output_is_incomplete() {
    let mut stream = ResponsesStream::new("resp_no_finish".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "partial" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.finish());

    let incomplete = terminal_response(&events, "response.incomplete");
    assert_eq!(incomplete["response"]["status"], "incomplete");
    assert_eq!(
        incomplete["response"]["output"][0]["content"][0]["text"],
        "partial"
    );
    assert_eq!(
        named_events(&events, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
}

#[test]
fn stream_preserves_tool_extra_content() {
    let extra = json!({
        "google": { "thought_signature": "sig-stream" }
    });
    let mut stream = ResponsesStream::new("resp_extra".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_extra",
                    "extra_content": extra,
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
    assert_eq!(completed["response"]["output"][0]["extra_content"], extra);
}

#[test]
fn stream_function_arguments_emit_each_whitespace_fragment_immediately() {
    let mut stream = ResponsesStream::new("resp_live_whitespace".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_live_space",
                    "function": {
                        "name": "lookup",
                        "arguments": "{ \"a\": 1 }"
                    }
                }]
            },
            "finish_reason": null
        }]
    }));
    let whitespace_events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": "\n" }
                }]
            },
            "finish_reason": null
        }]
    }));
    assert_eq!(
        named_events(&events, "response.function_call_arguments.delta").len(),
        1
    );
    assert_eq!(
        named_events(&whitespace_events, "response.function_call_arguments.delta").len(),
        1
    );
    events.extend(whitespace_events);
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": " " }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.function_call_arguments.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    assert_eq!(deltas, "{ \"a\": 1 }\n ");
}

#[test]
fn stream_function_arguments_emit_whitespace_only_tail_fragments() {
    let raw_arguments = "{ \"a\": 1 }\n \t";
    let mut stream = ResponsesStream::new("resp_whitespace_tail".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_space_tail",
                    "function": {
                        "name": "lookup",
                        "arguments": "{ \"a\": 1 }"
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
                    "function": { "arguments": "\n" }
                }]
            },
            "finish_reason": null
        }]
    })));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": " \t" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.function_call_arguments.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    let done = named_events(&events, "response.function_call_arguments.done");
    let item = named_events(&events, "response.output_item.done");
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(deltas, raw_arguments);
    assert_eq!(done[0]["arguments"], raw_arguments);
    assert_eq!(item[0]["item"]["arguments"], raw_arguments);
    assert_eq!(
        completed["response"]["output"][0]["arguments"],
        raw_arguments
    );
}

#[test]
fn stream_function_arguments_flush_trailing_whitespace_before_done() {
    let raw_arguments = "{ \"a\": 1 }\n";
    let mut stream = ResponsesStream::new("resp_trailing_space".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_space",
                    "function": {
                        "name": "lookup",
                        "arguments": "{ \"a\": 1 }"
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
                    "function": { "arguments": "\n" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.function_call_arguments.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    let done = named_events(&events, "response.function_call_arguments.done");
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(deltas, raw_arguments);
    assert_eq!(done[0]["arguments"], raw_arguments);
    assert_eq!(
        completed["response"]["output"][0]["arguments"],
        raw_arguments
    );
}

#[test]
fn stream_empty_function_arguments_emit_one_empty_object_delta() {
    for raw_arguments in ["", "   "] {
        let mut stream = ResponsesStream::new(
            format!("resp_empty_arguments_{}", raw_arguments.len()),
            "model".to_string(),
        );
        let mut events = stream.push(&json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_empty",
                        "function": {
                            "name": "lookup",
                            "arguments": raw_arguments
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }));
        events.extend(stream.finish());

        let deltas = named_events(&events, "response.function_call_arguments.delta");
        let done = named_events(&events, "response.function_call_arguments.done");
        let item_done = named_events(&events, "response.output_item.done");
        let completed = terminal_response(&events, "response.completed");

        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0]["delta"], "{}");
        assert_eq!(done[0]["arguments"], "{}");
        assert_eq!(item_done[0]["item"]["arguments"], "{}");
        assert_eq!(completed["response"]["output"][0]["arguments"], "{}");
    }
}

#[test]
fn stream_function_arguments_preserve_raw_bytes_across_all_outputs() {
    let raw_arguments = "{ \"b\": 2,\n  \"a\": \"x\" }";
    let mut stream = ResponsesStream::new("resp_raw_arguments".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_raw",
                    "function": {
                        "name": "lookup",
                        "arguments": "{ \"b\": 2,"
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
                        "arguments": "\n  \"a\": \"x\" }"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.function_call_arguments.delta")
        .into_iter()
        .filter_map(|event| event["delta"].as_str().map(str::to_string))
        .collect::<String>();
    let done = named_events(&events, "response.function_call_arguments.done");
    let item_done = named_events(&events, "response.output_item.done");
    let completed = terminal_response(&events, "response.completed");

    assert_eq!(deltas, raw_arguments);
    assert_eq!(done[0]["arguments"], raw_arguments);
    assert_eq!(item_done[0]["item"]["arguments"], raw_arguments);
    assert_eq!(
        completed["response"]["output"][0]["arguments"],
        raw_arguments
    );
}

#[test]
fn streams_custom_tool_input_as_raw_text_after_complete_arguments() {
    let patch = "*** Begin Patch\n*** Add File: note.txt\n+hello\n*** End Patch";
    let request = json!({
        "tools": [{
            "type": "custom",
            "name": "apply_patch"
        }]
    });
    let mut stream = ResponsesStream::with_shape(
        "resp_patch".to_string(),
        "model".to_string(),
        ToolShape::from_request(&request),
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_patch",
                    "function": {
                        "name": "apply_patch",
                        "arguments": "{\"input\":\"*** Begin Patch\\n*** Add File: note.txt\\n"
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
                        "arguments": "+hello\\n*** End Patch\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    })));
    events.extend(stream.finish());

    let deltas = named_events(&events, "response.custom_tool_call_input.delta");
    let done = named_events(&events, "response.custom_tool_call_input.done");
    let items = named_events(&events, "response.output_item.done");

    assert_eq!(deltas.len(), 1);
    assert_eq!(deltas[0]["delta"], patch);
    assert_eq!(done.len(), 1);
    assert_eq!(done[0]["input"], patch);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0]["item"]["type"], "custom_tool_call");
    assert_eq!(items[0]["item"]["input"], patch);
    assert!(
        items[0]["item"]["id"].as_str().unwrap().starts_with("ctc_"),
        "{}",
        items[0]
    );
}

#[test]
fn completed_stream_includes_accumulated_output() {
    let mut stream = ResponsesStream::new("resp_output".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning_content": "think",
                "content": "answer",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": { "name": "lookup", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    let terminal = terminal_response(&events, "response.completed");
    let output = terminal["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 3);
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[1]["content"][0]["text"], "answer");
    assert_eq!(output[2]["type"], "function_call");
    assert_eq!(output[2]["call_id"], "call_1");
}

#[test]
fn stream_splits_inline_think_without_leaking_tags() {
    let mut stream = ResponsesStream::new("resp_think".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "content": "<think>check files</think>\nDone."
            },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let output = completed["response"]["output"].as_array().unwrap();
    assert_eq!(output[0]["type"], "reasoning");
    assert_eq!(output[0]["summary"][0]["text"], "check files");
    assert_eq!(output[1]["type"], "message");
    assert_eq!(output[1]["content"][0]["text"], "Done.");
    let joined = String::from_utf8(events.concat()).unwrap();
    assert!(!joined.contains("<think>"));
    assert!(!joined.contains("</think>"));
}

#[test]
fn stream_preserves_service_tier_and_system_fingerprint() {
    let mut stream = ResponsesStream::new("resp_meta".to_string(), "requested-model".to_string());
    let mut events = stream.push(&json!({
        "id": "chatcmpl-meta",
        "model": "upstream-model",
        "service_tier": "priority",
        "system_fingerprint": "fp-stream",
        "choices": [{
            "delta": { "content": "hello" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let created = named_events(&events, "response.created");
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(created[0]["response"]["service_tier"], "priority");
    assert_eq!(created[0]["response"]["system_fingerprint"], "fp-stream");
    assert_eq!(completed["response"]["service_tier"], "priority");
    assert_eq!(completed["response"]["system_fingerprint"], "fp-stream");
}

#[test]
fn stream_uses_upstream_metadata_and_emits_in_progress() {
    let mut stream =
        ResponsesStream::new("resp_requested".to_string(), "requested-model".to_string());
    let mut events = stream.push(&json!({
        "id": "chatcmpl-upstream",
        "created": 42,
        "model": "upstream-model",
        "choices": [{
            "delta": { "content": "hello" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let created = named_events(&events, "response.created");
    let in_progress = named_events(&events, "response.in_progress");
    let completed = terminal_response(&events, "response.completed");

    assert_eq!(created.len(), 1);
    assert_eq!(created[0]["response"]["id"], "resp_upstream");
    assert_eq!(created[0]["response"]["model"], "upstream-model");
    assert_eq!(created[0]["response"]["created_at"], 42);
    assert_eq!(in_progress.len(), 1);
    assert_eq!(completed["response"]["id"], "resp_upstream");
    assert_eq!(completed["response"]["model"], "upstream-model");
    assert_eq!(completed["response"]["created_at"], 42);
}

#[test]
fn stream_keeps_only_one_terminal_when_error_arrives_after_output() {
    let mut stream = ResponsesStream::new("resp_error_terminal".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "visible" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.fail("upstream_network_error", "connection reset"));
    events.extend(stream.push(&json!({
        "error": { "message": "late timeout", "type": "server_error" }
    })));
    events.extend(stream.finish());

    let names = event_names(&events);
    assert_eq!(
        names
            .iter()
            .filter(|name| matches!(
                name.as_str(),
                "response.completed" | "response.incomplete" | "response.failed"
            ))
            .count(),
        1
    );
    assert_eq!(named_events(&events, "response.failed").len(), 1);
}

#[test]
fn stream_ignores_all_events_after_completed_terminal() {
    let mut stream = ResponsesStream::new("resp_terminal_lock".to_string(), "model".to_string());
    let first = stream.push(&json!({
        "choices": [{
            "delta": { "content": "first" },
            "finish_reason": "stop"
        }]
    }));
    let mut events = first;
    events.extend(stream.finish());
    let expected = events.clone();

    events.extend(stream.push(&json!({
        "choices": [{
            "delta": { "content": "late", "tool_calls": [{
                "index": 0,
                "id": "call_late",
                "function": { "name": "read_file", "arguments": "{}" }
            }] },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 99, "completion_tokens": 99 }
    })));
    events.extend(stream.fail("late_error", "late failure"));
    events.extend(stream.finish());

    assert_eq!(events, expected);
    assert_eq!(named_events(&events, "response.completed").len(), 1);
}

#[test]
fn streams_text_and_terminal_events_in_order() {
    let mut stream = ResponsesStream::new("resp_1".to_string(), "deepseek-v4.1-flash".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "hello" },
            "finish_reason": null
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {},
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5 }
    })));
    events.extend(stream.finish());

    let joined = String::from_utf8(events.concat()).unwrap();
    let names: Vec<&str> = joined
        .lines()
        .filter_map(|line| line.strip_prefix("event: "))
        .collect();
    assert_eq!(
        names,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    assert!(joined.contains("\"input_tokens\":3"));
    assert!(joined.contains("\"output_tokens\":2"));
}

#[test]
fn non_stream_missing_finish_without_output_fails() {
    let chat = json!({
        "id": "chatcmpl-empty",
        "choices": [{
            "message": { "role": "assistant", "content": null },
            "finish_reason": null
        }]
    });

    let error = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap_err();

    assert!(error.message().contains("finish_reason"));
}

#[test]
fn non_stream_missing_finish_with_output_is_incomplete() {
    let chat = json!({
        "id": "chatcmpl-no-finish",
        "choices": [{
            "message": { "role": "assistant", "content": "partial" },
            "finish_reason": null
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["status"], "incomplete");
    assert_eq!(response["output"][0]["content"][0]["text"], "partial");
}

#[test]
fn non_stream_splits_inline_think_from_content() {
    let chat = json!({
        "id": "chatcmpl-think",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "<think>check files</think>\nDone."
            },
            "finish_reason": "stop"
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["output"][0]["type"], "reasoning");
    assert_eq!(response["output"][0]["summary"][0]["text"], "check files");
    assert_eq!(response["output"][1]["type"], "message");
    assert_eq!(response["output"][1]["content"][0]["text"], "Done.");
}

#[test]
fn non_stream_legacy_function_call_preserves_raw_arguments() {
    let raw_arguments = "{ \"path\": \"README.md\" }";
    let chat = json!({
        "id": "chatcmpl-legacy-raw",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "function_call": {
                    "name": "read_file",
                    "arguments": raw_arguments
                }
            },
            "finish_reason": "function_call"
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["output"][0]["arguments"], raw_arguments);
}

#[test]
fn non_stream_ignores_empty_legacy_function_call_placeholder() {
    let chat = json!({
        "id": "chatcmpl-empty-legacy",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "planned",
                "function_call": {
                    "name": "",
                    "arguments": ""
                }
            },
            "finish_reason": "stop"
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["output"][0]["content"][0]["text"], "planned");
    assert!(response["output"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["type"] != "function_call"));
}

#[test]
fn non_stream_maps_legacy_function_call() {
    let chat = json!({
        "id": "chatcmpl-legacy",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "function_call": {
                    "name": "read_file",
                    "arguments": "{\"path\":\"README.md\"}"
                }
            },
            "finish_reason": "function_call"
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["output"][0]["type"], "function_call");
    assert_eq!(response["output"][0]["name"], "read_file");
    assert_eq!(
        response["output"][0]["arguments"],
        "{\"path\":\"README.md\"}"
    );
}

#[test]
fn non_stream_maps_content_parts_refusal_and_upstream_model() {
    let chat = json!({
        "id": "chatcmpl-parts",
        "created": 42,
        "model": "upstream-model",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": [
                    { "type": "text", "text": "hello" },
                    { "type": "refusal", "refusal": "blocked" }
                ]
            },
            "finish_reason": "stop"
        }]
    });

    let response = chat_to_responses(&chat, "requested-model", &ToolShape::default()).unwrap();

    assert_eq!(response["id"], "resp_parts");
    assert_eq!(response["created_at"], 42);
    assert_eq!(response["model"], "upstream-model");
    assert_eq!(
        response["output"][0]["content"][0],
        json!({
            "type": "output_text",
            "text": "hello",
            "annotations": []
        })
    );
    assert_eq!(
        response["output"][0]["content"][1],
        json!({
            "type": "refusal",
            "refusal": "blocked"
        })
    );
}

#[test]
fn non_stream_function_arguments_preserve_raw_bytes() {
    let raw_arguments = "{ \"b\": 2,\n  \"a\": \"x\" }";
    let chat = json!({
        "id": "chatcmpl-raw",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_raw",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": raw_arguments
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });

    let response = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap();

    assert_eq!(response["output"][0]["arguments"], raw_arguments);
}

#[test]
fn stream_error_uses_normalized_upstream_code_and_message() {
    let mut stream = ResponsesStream::new("resp_error".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "error": {
            "base_resp": {
                "status_code": 2013,
                "status_msg": "invalid params"
            }
        }
    }));
    events.extend(stream.finish());

    let failed = terminal_response(&events, "response.failed");
    assert_eq!(failed["response"]["error"]["code"], "2013");
    assert_eq!(failed["response"]["error"]["message"], "invalid params");
}

#[test]
fn usage_only_stream_fails_and_unknown_finish_reason_remains_completed() {
    let mut usage_only = ChatEventNormalizer::new(
        "resp_usage_only".to_string(),
        "model".to_string(),
        ToolShape::default(),
    );
    let mut events = usage_only.push(&json!({
        "choices": [],
        "usage": { "total_tokens": 1 }
    }));
    events.extend(usage_only.finish());
    let failed = events
        .iter()
        .find_map(|event| match event {
            TranslationEvent::ResponseFailed { error, .. } => Some(error),
            _ => None,
        })
        .expect("usage-only stream must fail");
    assert_eq!(failed.code(), "incomplete_stream");

    let mut unknown = ChatEventNormalizer::new(
        "resp_unknown_finish".to_string(),
        "model".to_string(),
        ToolShape::default(),
    );
    let mut events = unknown.push(&json!({
        "choices": [{
            "delta": { "content": "done" },
            "finish_reason": "provider_terminal_state"
        }]
    }));
    events.extend(unknown.finish());
    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseCompleted { response }
            if response["status"] == "completed"
                && response["output"][0]["content"][0]["text"] == "done"
    )));
}

#[test]
fn stream_budget_counts_utf8_bytes_for_text_reasoning_refusal_and_custom_input() {
    for field in ["content", "reasoning_content", "refusal"] {
        let mut exact =
            ResponsesStream::new(format!("resp_utf8_exact_{field}"), "model".to_string())
                .with_max_bytes(6);
        let mut events = exact.push(&json!({
            "choices": [{
                "delta": { field: "你好" },
                "finish_reason": "stop"
            }]
        }));
        events.extend(exact.finish());
        assert_eq!(
            named_events(&events, "response.completed").len(),
            1,
            "field {field} should fit exactly: {:?}",
            event_names(&events)
        );
        assert_eq!(
            named_events(&events, "response.failed"),
            Vec::<Value>::new()
        );

        let mut too_small =
            ResponsesStream::new(format!("resp_utf8_over_{field}"), "model".to_string())
                .with_max_bytes(5);
        let mut events = too_small.push(&json!({
            "choices": [{
                "delta": { field: "你好" },
                "finish_reason": "stop"
            }]
        }));
        events.extend(too_small.finish());
        assert_eq!(
            named_events(&events, "response.failed")[0]["response"]["error"]["code"],
            "response_too_large"
        );
    }

    let shape = ToolShape::from_request(&json!({
        "tools": [{ "type": "custom", "name": "apply_patch" }]
    }));
    let arguments = "{\"input\":\"你好\"}";
    let exact_limit = arguments.len() + 1 + "apply_patch".len();
    let mut exact = ResponsesStream::with_shape(
        "resp_custom_utf8_exact".to_string(),
        "model".to_string(),
        shape.clone(),
    )
    .with_max_bytes(exact_limit);
    let mut events = exact.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "c",
                    "function": { "name": "apply_patch", "arguments": arguments }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(exact.finish());
    let completed = terminal_response(&events, "response.completed");
    assert_eq!(completed["response"]["output"][0]["input"], "你好");

    let mut too_small = ResponsesStream::with_shape(
        "resp_custom_utf8_over".to_string(),
        "model".to_string(),
        shape,
    )
    .with_max_bytes(exact_limit - 1);
    let mut events = too_small.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "c",
                    "function": { "name": "apply_patch", "arguments": arguments }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(too_small.finish());
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );
}

#[test]
fn first_finish_reason_is_not_overwritten_by_a_later_completion_chunk() {
    let mut normalizer = ChatEventNormalizer::new(
        "resp_finish_reason".to_string(),
        "model".to_string(),
        ToolShape::default(),
    );
    let mut events = normalizer.push(&json!({
        "choices": [{
            "index": 0,
            "delta": { "content": "complete" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(normalizer.push(&json!({
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "length"
        }]
    })));
    events.extend(normalizer.finish());

    assert!(events.iter().any(|event| matches!(
        event,
        TranslationEvent::ResponseCompleted { response }
            if response["status"] == "completed"
                && response["output"][0]["content"][0]["text"] == "complete"
    )));
    assert!(!events
        .iter()
        .any(|event| matches!(event, TranslationEvent::ResponseIncomplete { .. })));
}

#[test]
fn refusal_only_events_render_and_collect_to_the_same_message() {
    let chunks = [
        json!({
            "choices": [{
                "index": 0,
                "delta": { "refusal": "not " },
                "finish_reason": null
            }]
        }),
        json!({
            "choices": [{
                "index": 0,
                "delta": { "refusal": "allowed" },
                "finish_reason": "stop"
            }]
        }),
    ];
    let mut normalizer = ChatEventNormalizer::new(
        "resp_refusal_matrix".to_string(),
        "model".to_string(),
        ToolShape::default(),
    );
    let mut events = normalizer.push(&chunks[0]);
    events.extend(normalizer.push(&chunks[1]));
    events.extend(normalizer.finish());
    let mut collector = ResponsesResponseCollector::new();
    for event in &events {
        collector.push(event);
    }
    let collected = collector.finish().unwrap();

    let mut stream =
        ResponsesStream::new("resp_refusal_matrix_sse".to_string(), "model".to_string());
    let mut sse = stream.push(&chunks[0]);
    sse.extend(stream.push(&chunks[1]));
    sse.extend(stream.finish());
    let completed = terminal_response(&sse, "response.completed");

    assert_eq!(
        output_signature(&collected),
        vec!["message:refusal:not allowed".to_string()]
    );
    assert_eq!(
        output_signature(&collected),
        output_signature(&completed["response"])
    );
}

#[test]
fn normalizer_collector_and_sse_renderer_share_mixed_output_contract() {
    let (shape, chunks) = mixed_translation_fixture();
    let mut normalizer = ChatEventNormalizer::new(
        "resp_mixed".to_string(),
        "requested".to_string(),
        shape.clone(),
    );
    let mut events = Vec::new();
    for chunk in &chunks {
        events.extend(normalizer.push(chunk));
    }
    events.extend(normalizer.finish());

    let terminals = events
        .iter()
        .filter(|event| {
            matches!(
                event,
                TranslationEvent::ResponseCompleted { .. }
                    | TranslationEvent::ResponseIncomplete { .. }
                    | TranslationEvent::ResponseFailed { .. }
            )
        })
        .count();
    assert_eq!(terminals, 1);
    let output_indices = events
        .iter()
        .filter_map(|event| match event {
            TranslationEvent::ReasoningStarted { output_index, .. }
            | TranslationEvent::MessageStarted { output_index, .. }
            | TranslationEvent::ToolCallStarted { output_index, .. } => Some(*output_index),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(output_indices, vec![0, 1, 2, 3, 4]);
    assert_eq!(
        message_content_parts(&events),
        vec![(0, "output_text".to_string()), (1, "refusal".to_string())]
    );
    assert_mixed_tool_events(&events);

    let mut collector = ResponsesResponseCollector::new();
    for event in &events {
        collector.push(event);
    }
    let response = collector.finish().unwrap();
    let expected = vec![
        "reasoning:think".to_string(),
        "message:output_text: answer|refusal:not allowed".to_string(),
        "function:read:fs:{\"path\":\"a.txt\"}".to_string(),
        "custom:apply_patch:patch one".to_string(),
        "tool_search:{\"query\":\"CNB models\"}".to_string(),
    ];
    assert_eq!(output_signature(&response), expected);
    assert_eq!(response["model"], "upstream-model");
    assert_eq!(response["created_at"], 42);
    assert_eq!(response["usage"]["total_tokens"], 12);

    let mut stream =
        ResponsesStream::with_shape("resp_mixed_sse".to_string(), "requested".to_string(), shape);
    let mut sse = Vec::new();
    for chunk in &chunks {
        sse.extend(stream.push(chunk));
    }
    sse.extend(stream.finish());
    let content_parts = named_events(&sse, "response.content_part.added");
    assert_eq!(
        content_parts
            .iter()
            .filter_map(|event| {
                let part_type = event["part"]["type"].as_str()?;
                (matches!(part_type, "output_text" | "refusal")).then(|| {
                    (
                        event["content_index"].as_u64().unwrap_or_default(),
                        part_type.to_string(),
                    )
                })
            })
            .collect::<Vec<_>>(),
        vec![(0, "output_text".to_string()), (1, "refusal".to_string())]
    );
    let refusal = named_events(&sse, "response.refusal.delta");
    assert_eq!(refusal[0]["content_index"], 1);
    let completed = terminal_response(&sse, "response.completed");
    assert_eq!(output_signature(&completed["response"]), expected);
    assert_eq!(completed["response"]["usage"]["total_tokens"], 12);
}

#[test]
fn stream_cleaner_changes_only_text_deltas() {
    let mut stream = ResponsesStream::with_shape_and_cleaner(
        "resp_clean".to_string(),
        "model".to_string(),
        ToolShape::default(),
        Some(test_cleaner_arc()),
    );
    let events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning_content": "secret reasoning",
                "content": "secret text"
            },
            "finish_reason": "stop"
        }]
    }));
    let joined = events
        .iter()
        .map(|event| String::from_utf8_lossy(event))
        .collect::<String>();

    assert!(joined.contains("secret reasoning"));
    assert!(joined.contains("redacted text"));
    assert!(!joined.contains("secret text"));
}

#[test]
fn non_stream_cleaner_changes_only_text_outputs() {
    let chat = json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "secret text",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "secret_tool", "arguments": "{\"value\":\"secret\"}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let response = chat_to_responses_with_cleaner(
        &chat,
        "model",
        &ToolShape::default(),
        Some(test_cleaner_arc()),
    )
    .unwrap();

    assert_eq!(response["output"][0]["content"][0]["text"], "redacted text");
    assert_eq!(response["output"][1]["name"], "secret_tool");
    assert_eq!(response["output"][1]["arguments"], "{\"value\":\"secret\"}");
}

#[test]
fn stream_budget_charges_whitespace_held_by_inline_think_before_output() {
    let mut stream = ResponsesStream::new("resp_inline_budget".to_string(), "model".to_string())
        .with_max_bytes(4);
    let events = stream.push(&json!({
        "choices": [{ "delta": { "content": "     " }, "finish_reason": null }]
    }));
    let failed = terminal_response(&events, "response.failed");
    assert_eq!(failed["response"]["error"]["code"], "response_too_large");
    assert_eq!(stream.finish(), Vec::<bytes::Bytes>::new());
}

#[test]
fn stream_budget_charges_reasoning_separator_holdback() {
    let mut stream =
        ResponsesStream::new("resp_reasoning_holdback".to_string(), "model".to_string())
            .with_max_bytes(20);
    let first = stream.push(&json!({
        "choices": [{ "delta": { "content": "<think>ok" }, "finish_reason": null }]
    }));
    assert_eq!(
        named_events(&first, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
    let events = stream.push(&json!({
        "choices": [{ "delta": { "content": "\r\n\r\n\r\n\r\n\r\n\r\n" }, "finish_reason": null }]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );
}

#[test]
fn final_output_is_sorted_by_output_index() {
    let mut stream = ResponsesStream::new("resp_output_order".to_string(), "model".to_string());
    let first = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_first",
                    "function": { "name": "lookup", "arguments": "{}" }
                }]
            },
            "finish_reason": null
        }]
    }));
    assert_eq!(
        named_events(&first, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": "after tool" },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let output = completed["response"]["output"].as_array().unwrap();
    assert_eq!(output[0]["type"], "function_call");
    assert_eq!(output[1]["type"], "message");
}

#[test]
fn stream_synthesizes_missing_call_ids_without_collisions() {
    let mut stream = ResponsesStream::new("resp_call_ids".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [
                    {
                        "index": 0,
                        "function": { "name": "missing", "arguments": "{}" }
                    },
                    {
                        "index": 1,
                        "id": "call_0",
                        "function": { "name": "explicit", "arguments": "{}" }
                    }
                ]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let calls = completed["response"]["output"].as_array().unwrap();
    assert_eq!(calls[0]["call_id"], "call_0_2");
    assert_eq!(calls[1]["call_id"], "call_0");
}

#[test]
fn finish_reason_allows_later_content_and_tracks_usage() {
    let mut stream = ResponsesStream::new("resp_finish_latch".to_string(), "model".to_string());
    let first = stream.push(&json!({
        "choices": [{
            "delta": { "content": "kept" },
            "finish_reason": "stop"
        }]
    }));
    assert_eq!(
        named_events(&first, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": { "content": " ignored" },
            "finish_reason": null
        }],
        "usage": { "prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7 }
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    assert_eq!(
        completed["response"]["output"][0]["content"][0]["text"],
        "kept ignored"
    );
    assert_eq!(completed["response"]["usage"]["total_tokens"], 7);
}

#[test]
fn finish_reason_allows_late_tool_and_reasoning_output() {
    let mut stream = ResponsesStream::new("resp_finish_tools".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_done",
                    "function": { "name": "lookup", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    }));
    events.extend(stream.push(&json!({
        "choices": [{
            "delta": {
                "content": "ignored",
                "reasoning_content": "ignored",
                "tool_calls": [{
                    "index": 1,
                    "id": "call_late",
                    "function": { "name": "late", "arguments": "{}" }
                }]
            },
            "finish_reason": null
        }]
    })));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let output = completed["response"]["output"].as_array().unwrap();
    assert_eq!(output.len(), 4);
    assert_eq!(output[0]["type"], "function_call");
    assert_eq!(output[0]["call_id"], "call_done");
    assert_eq!(output[1]["type"], "reasoning");
    assert_eq!(output[2]["type"], "message");
    assert_eq!(output[3]["type"], "function_call");
    assert_eq!(output[3]["call_id"], "call_late");
}

#[test]
fn error_after_finish_reason_still_fails_the_response_once() {
    let mut stream = ResponsesStream::new("resp_finish_error".to_string(), "model".to_string());
    let first = stream.push(&json!({
        "choices": [{
            "delta": { "content": "partial" },
            "finish_reason": "stop"
        }]
    }));
    assert_eq!(
        named_events(&first, "response.failed"),
        Vec::<serde_json::Value>::new()
    );
    let mut events = stream.push(&json!({
        "error": { "message": "late failure", "code": "upstream_failed" }
    }));
    events.extend(stream.finish());

    let failed = named_events(&events, "response.failed");
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["response"]["error"]["code"], "upstream_failed");
}
