use super::*;
use crate::roles::RoleChanges;
use serde_json::Value;

#[test]
fn preparation_forces_upstream_stream_and_keeps_client_intent() {
    let input = br#"{"model":"deepseek-v4","stream":false}"#;
    let prepared = prepare_chat_request(input);
    let value = prepared
        .value()
        .expect("valid JSON object should be parsed");

    assert_eq!(value["stream"], true);
    assert!(!prepared.request().downstream_stream());
    assert_eq!(prepared.request().requested_model(), "deepseek-v4");
    assert!(prepared.body_changed());
    let body: Value = serde_json::from_slice(&prepared.rewritten_body().unwrap()).unwrap();
    assert_eq!(body["stream"], true);
}

#[test]
fn preparation_defaults_missing_stream_to_non_streaming() {
    let input = br#"{"model":"model"}"#;
    let prepared = prepare_chat_request(input);
    let value = prepared.value().unwrap();

    assert_eq!(value["stream"], true);
    assert!(!prepared.request().downstream_stream());
    assert!(prepared.body_changed());
}

#[test]
fn preparation_preserves_original_streaming_intent_and_non_json_body() {
    let input = br#"{"model":"model","stream":true}"#;
    let prepared = prepare_chat_request(input);
    assert_eq!(prepared.value().unwrap()["stream"], true);
    assert!(prepared.request().downstream_stream());
    assert!(!prepared.body_changed());

    let prepared = prepare_chat_request(b"not json");
    assert!(!prepared.request().valid_json_object());
    assert!(!prepared.request().downstream_stream());
    assert!(prepared.rewritten_body().is_none());
    assert!(prepared.value().is_none());
    assert!(!prepared.body_changed());
}

#[test]
fn preparation_normalizes_developer_roles_by_default() {
    let input = br#"{"model":"model","stream":true,"messages":[{"role":"developer","content":"rules"},{"role":"DEVELOPER","content":"more"},{"role":"user","content":"hello"},{"role":"assistant","content":"ok"},{"role":"tool","content":"result"}]}"#;
    let prepared = prepare_chat_request(input);
    let value = prepared.value().unwrap();

    assert_eq!(prepared.role_changes().developer_to_system, 2);
    assert!(prepared.body_changed());
    assert_eq!(value["messages"][0]["role"], "system");
    assert_eq!(value["messages"][1]["role"], "system");
    assert_eq!(value["messages"][0]["content"], "rules");
    assert_eq!(value["messages"][1]["content"], "more");
    assert_eq!(value["messages"][2]["role"], "user");
    assert_eq!(value["messages"][3]["role"], "assistant");
    assert_eq!(value["messages"][4]["role"], "tool");
    let upstream = serde_json::from_slice::<Value>(&prepared.rewritten_body().unwrap()).unwrap();
    assert_eq!(upstream["messages"][0]["role"], "system");
    assert_eq!(upstream["messages"][1]["role"], "system");
}

#[test]
fn preparation_reuses_bytes_when_roles_are_already_normalized() {
    let input =
        br#"{"model":"model","stream":true,"messages":[{"role":"system","content":"rules"}]}"#;
    let prepared = prepare_chat_request(input);

    assert_eq!(prepared.role_changes(), RoleChanges::default());
    assert!(!prepared.body_changed());
    assert!(prepared.rewritten_body().is_none());
}

#[test]
fn request_mutator_runs_before_final_encoding() {
    let input =
        br#"{"model":"model","stream":true,"messages":[{"role":"developer","content":"rules"}]}"#;
    let prepared = prepare_chat_request_with(input, |value| {
        value["messages"][0]["content"] = Value::String("rewritten rules".to_string());
        Ok(true)
    })
    .unwrap();

    assert_eq!(prepared.role_changes().developer_to_system, 1);
    assert!(prepared.body_changed());
    let body: Value = serde_json::from_slice(&prepared.rewritten_body().unwrap()).unwrap();
    assert_eq!(body["stream"], true);
    assert_eq!(body["messages"][0]["role"], "system");
    assert_eq!(body["messages"][0]["content"], "rewritten rules");
}

#[test]
fn chat_accumulator_enforces_its_configured_limit() {
    let mut accumulator = ChatCompletionAccumulator::new(16);
    let error = accumulator
        .push_data(r#"{"choices":[{"index":0}]}"#)
        .unwrap_err();

    assert_eq!(error.kind(), crate::error::ErrorKind::LimitExceeded);
    assert!(error.message().contains("configured limit"));
}

#[test]
fn aggregation_combines_text_reasoning_and_tools() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"id":"chatcmpl-1","created":1,"model":"upstream","choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"run","arguments":"{\"a\":"}}]},"finish_reason":"tool_calls"}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":null}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":3,"completion_tokens":4,"total_tokens":7}}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let result = accumulator.finish("requested").unwrap();
    assert_eq!(result["model"], "upstream");
    assert_eq!(result["choices"][0]["message"]["content"], "hello");
    assert_eq!(
        result["choices"][0]["message"]["reasoning_content"],
        "think"
    );
    assert_eq!(
        result["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"a\":1}"
    );
    assert_eq!(
        result["choices"][0]["message"]["tool_calls"][0]["id"],
        "call-1"
    );
    assert_eq!(result["usage"]["total_tokens"], 7);
}

#[test]
fn aggregation_rejects_truncated_and_error_streams() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}"#,
    )
    .unwrap();
    assert_eq!(
        accumulator.finish("model").unwrap_err().code(),
        "incomplete_stream"
    );

    let mut accumulator = ChatCompletionAccumulator::default();
    assert!(process_sse_line(
        &mut accumulator,
        br#"data: {"error":{"message":"rate limited"}}"#,
    )
    .is_err());
}

#[test]
fn aggregation_merges_multiple_choices() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":1,"delta":{"content":"second"},"finish_reason":"stop"},{"index":0,"delta":{"content":"first"},"finish_reason":"stop"}],"usage":{"total_tokens":2}}"#,
    )
    .unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["index"], 0);
    assert_eq!(result["choices"][0]["message"]["content"], "first");
    assert_eq!(result["choices"][1]["index"], 1);
    assert_eq!(result["choices"][1]["message"]["content"], "second");
}

#[test]
fn malformed_upstream_json_is_an_upstream_error() {
    let mut accumulator = ChatCompletionAccumulator::default();
    let error = process_sse_line(&mut accumulator, b"data: {not json").unwrap_err();

    assert_eq!(error.kind(), crate::error::ErrorKind::Upstream);
    assert!(
        error.message().is_ascii(),
        "error message should stay in English: {}",
        error.message()
    );
}

#[test]
fn incomplete_stream_messages_are_english() {
    let accumulator = ChatCompletionAccumulator::default();
    let error = accumulator.finish("model").unwrap_err();

    assert_eq!(error.kind(), crate::error::ErrorKind::IncompleteStream);
    assert!(
        error.message().is_ascii(),
        "error message should stay in English: {}",
        error.message()
    );
}

#[test]
fn force_stream_ignores_string_values_and_recognizes_escaped_keys() {
    let body = force_top_level_stream_true(br#"{"model":"stream"}"#);
    assert_eq!(&body[..], br#"{"model":"stream","stream":true}"#);

    let body = force_top_level_stream_true(br#"{"str\u0065am":false,"model":"m"}"#);
    assert_eq!(&body[..], br#"{"str\u0065am":true,"model":"m"}"#);

    let body = force_top_level_stream_true(br#"{"stream":"not-a-bool"}"#);
    assert_eq!(&body[..], br#"{"stream":true}"#);

    let body = force_top_level_stream_true(br#"{"stream":false,"model":"m","stream":true}"#);
    assert_eq!(&body[..], br#"{"stream":true,"model":"m","stream":true}"#);
}

#[test]
fn aggregation_completes_legacy_function_calls() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"function_call":{"name":"read_file","arguments":"{}"}},"finish_reason":"function_call"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["finish_reason"], "function_call");
    assert_eq!(
        result["choices"][0]["message"]["function_call"]["name"],
        "read_file"
    );
    assert_eq!(
        result["choices"][0]["message"]["function_call"]["arguments"],
        "{}"
    );
}

#[test]
fn aggregation_ignores_empty_legacy_function_call_placeholder() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"planned","function_call":{"name":"","arguments":""}},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "planned");
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
    assert!(result["choices"][0]["message"]
        .get("function_call")
        .is_none());
}

#[test]
fn aggregation_stores_refusal_on_the_message_field() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"refusal":"not "},"finish_reason":null}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"refusal":"allowed"},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["message"]["refusal"], "not allowed");
    assert!(result["choices"][0]["message"].get("content").is_some());
}

#[test]
fn process_sse_line_accepts_crlf_and_whitespace_after_data_prefix() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        b"data:   {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\r\n",
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data:   [DONE]  \r\n").unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "ok");
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
}

#[test]
fn aggregation_accepts_a_finish_reason_without_done_marker() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"complete"},"finish_reason":"stop"}]}"#,
    )
    .unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "complete");
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
}

#[test]
fn aggregation_keeps_interleaved_multiple_choices_stable() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":1,"delta":{"content":"second "},"finish_reason":null}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"first"},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":1,"delta":{"content":"choice"},"finish_reason":"stop"}],"usage":{"total_tokens":2}}"#,
    )
    .unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["index"], 0);
    assert_eq!(result["choices"][0]["message"]["content"], "first");
    assert_eq!(result["choices"][1]["index"], 1);
    assert_eq!(result["choices"][1]["message"]["content"], "second choice");
    assert_eq!(result["usage"]["total_tokens"], 2);
}

#[test]
fn aggregation_ignores_payloads_after_done() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"kept"},"finish_reason":"stop"}],"usage":{"total_tokens":1}}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":" dropped"},"finish_reason":"stop"}],"usage":{"total_tokens":99}}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, br#"data: {"error":{"message":"late"}}"#).unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "kept");
    assert_eq!(result["usage"]["total_tokens"], 1);
}

#[test]
fn aggregation_accepts_late_output_without_overwriting_finish_reason() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":"first"},"finish_reason":"stop"},{"index":1,"delta":{"content":"second "},"finish_reason":null}]}"#,
    )
    .unwrap();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"content":" late"},"finish_reason":"length"},{"index":1,"delta":{"content":"choice"},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let result = accumulator.finish("model").unwrap();
    assert_eq!(result["choices"][0]["message"]["content"], "first late");
    assert_eq!(result["choices"][0]["finish_reason"], "stop");
    assert_eq!(result["choices"][1]["message"]["content"], "second choice");
}

#[test]
fn aggregation_synthesizes_missing_call_ids_without_collisions() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"missing","arguments":"{}"}},{"index":1,"id":"call_0","function":{"name":"explicit","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let result = accumulator.finish("model").unwrap();
    let calls = result["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls[0]["id"], "call_0_2");
    assert_eq!(calls[1]["id"], "call_0");
}

#[test]
fn force_stream_leaves_invalid_json_and_trailing_garbage_unchanged() {
    for input in [
        &b"{\"stream\":false} trailing"[..],
        &b"[{\"stream\":false}]"[..],
        &b"\"stream\""[..],
    ] {
        assert_eq!(&force_top_level_stream_true(input)[..], input);
    }
}
