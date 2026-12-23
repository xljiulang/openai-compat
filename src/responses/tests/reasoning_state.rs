use super::*;
use crate::chat::{process_sse_line, ChatCompletionAccumulator};

const STATE_FIELD: &str = "openai_compat_reasoning_state";

fn reasoning_chat() -> Value {
    json!({
        "id": "chatcmpl-reasoning",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "answer",
                "reasoning_details": [{
                    "type": "reasoning.text",
                    "text": "think",
                    "signature": "sig-1",
                    "format": "v1",
                    "index": 0
                }]
            },
            "finish_reason": "stop"
        }]
    })
}

#[test]
fn reasoning_state_round_trips_through_responses_items() {
    let response = chat_to_responses(&reasoning_chat(), "model", &ToolShape::default()).unwrap();
    let reasoning = response["output"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["type"] == "reasoning")
        .unwrap();
    assert_eq!(reasoning["summary"][0]["text"], "think");
    assert_eq!(
        reasoning[STATE_FIELD]["data"]["reasoning_details"][0]["signature"],
        "sig-1"
    );

    let request = json!({
        "model": "model",
        "input": [
            reasoning.clone(),
            {
                "type": "message",
                "role": "assistant",
                "content": "answer"
            }
        ]
    });
    let chat = responses_to_chat(&request, false).unwrap();
    let assistant = chat["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "assistant")
        .unwrap();
    assert_eq!(assistant["reasoning_details"][0]["signature"], "sig-1");
    assert!(assistant.get("reasoning_content").is_none());
}

#[test]
fn streaming_preserves_reasoning_state_and_private_payload_out_of_text() {
    let mut stream = ResponsesStream::new("resp_reasoning".to_string(), "model".to_string());
    let mut events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning_details": [{
                    "text": "think",
                    "signature": "sig-stream",
                    "encrypted_content": "opaque",
                    "index": 0
                }]
            },
            "finish_reason": "stop"
        }]
    }));
    events.extend(stream.finish());

    let completed = terminal_response(&events, "response.completed");
    let reasoning = completed["response"]["output"][0].clone();
    assert_eq!(reasoning["summary"][0]["text"], "think");
    assert_eq!(
        reasoning[STATE_FIELD]["data"]["reasoning_details"][0]["signature"],
        "sig-stream"
    );
    assert!(!reasoning["summary"][0]["text"]
        .as_str()
        .unwrap()
        .contains("opaque"));
}

#[test]
fn chat_accumulator_preserves_reasoning_state() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"text":"think","signature":"sig-acc","index":0}]},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();

    let completion = accumulator.finish("model").unwrap();
    assert_eq!(
        completion["choices"][0]["message"][STATE_FIELD]["data"]["reasoning_details"][0]
            ["signature"],
        "sig-acc"
    );
    assert_eq!(
        completion["choices"][0]["message"]["reasoning_content"],
        "think"
    );
}

#[test]
fn chat_request_restores_accumulated_reasoning_state() {
    let mut accumulator = ChatCompletionAccumulator::default();
    process_sse_line(
        &mut accumulator,
        br#"data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"text":"think","signature":"sig-replay","index":0}]},"finish_reason":"stop"}]}"#,
    )
    .unwrap();
    process_sse_line(&mut accumulator, b"data: [DONE]").unwrap();
    let completion = accumulator.finish("model").unwrap();
    let request = json!({
        "model": "model",
        "messages": [completion["choices"][0]["message"].clone()]
    });
    let input = serde_json::to_vec(&request).unwrap();
    let prepared = crate::chat::prepare_chat_request(&input);
    let rewritten: Value = serde_json::from_slice(&prepared.rewritten_body().unwrap()).unwrap();
    assert_eq!(
        rewritten["messages"][0]["reasoning_details"][0]["signature"],
        "sig-replay"
    );
    assert!(rewritten["messages"][0].get(STATE_FIELD).is_none());
}

#[test]
fn invalid_reasoning_state_falls_back_to_visible_text() {
    let request = json!({
        "model": "model",
        "input": [
            {
                "type": "reasoning",
                "summary": [{ "type": "summary_text", "text": "visible" }],
                "openai_compat_reasoning_state": {
                    "version": 99,
                    "profile": "chat_reasoning_fields",
                    "data": { "reasoning_details": [{ "signature": "do-not-use" }] }
                }
            },
            {
                "type": "message",
                "role": "assistant",
                "content": "answer"
            }
        ]
    });
    assert!(ignored_feature_details(&request).contains(&"reasoning.state:invalid".to_string()));
    let chat = responses_to_chat(&request, false).unwrap();
    let assistant = chat["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "assistant")
        .unwrap();
    assert_eq!(assistant["reasoning_content"], "visible");
    assert!(assistant.get("reasoning_details").is_none());
}

#[test]
fn reasoning_state_is_accounted_by_stream_budget() {
    let mut stream = ResponsesStream::new("resp_budget_state".to_string(), "model".to_string())
        .with_max_bytes(32);
    let events = stream.push(&json!({
        "choices": [{
            "delta": {
                "reasoning_details": [{
                    "text": "think",
                    "signature": "x".repeat(160),
                    "index": 0
                }]
            },
            "finish_reason": "stop"
        }]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "response_too_large"
    );
}

#[test]
fn chat_request_removes_invalid_reasoning_state_extension() {
    let request = json!({
        "model": "model",
        "stream": true,
        "messages": [{
            "role": "assistant",
            "content": "visible",
            STATE_FIELD: {
                "version": 99,
                "profile": "chat_reasoning_fields",
                "data": { "signature": "must-not-leak" }
            }
        }]
    });
    let input = serde_json::to_vec(&request).unwrap();
    let prepared = crate::chat::prepare_chat_request(&input);
    let rewritten: Value = serde_json::from_slice(&prepared.rewritten_body().unwrap()).unwrap();

    assert!(rewritten["messages"][0].get(STATE_FIELD).is_none());
    assert_eq!(rewritten["messages"][0]["content"], "visible");
    assert!(!rewritten.to_string().contains("must-not-leak"));
}
