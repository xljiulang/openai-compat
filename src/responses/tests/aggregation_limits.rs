use super::*;
use crate::reasoning::reasoning_text;

#[test]
fn usage_total_saturates_instead_of_overflowing() {
    let usage = usage_to_responses(Some(&json!({
        "prompt_tokens": u64::MAX,
        "completion_tokens": 1
    })));
    assert_eq!(usage["total_tokens"], u64::MAX);
}

#[test]
fn null_include_usage_is_filled_in() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "stream_options": { "include_usage": null }
    });

    let chat = responses_to_chat(&request, true).unwrap();

    assert_eq!(chat["stream_options"], json!({ "include_usage": true }));
}

#[test]
fn multiple_choices_are_rejected_in_requests_and_responses() {
    let request = json!({
        "model": "model",
        "input": "hello",
        "n": 2
    });
    let error = responses_to_chat(&request, true).unwrap_err();
    assert_eq!(error.kind(), crate::error::ErrorKind::InvalidInput);
    assert_eq!(error.param(), Some("n"));

    let chat = json!({
        "choices": [
            { "message": { "role": "assistant", "content": "one" }, "finish_reason": "stop" },
            { "message": { "role": "assistant", "content": "two" }, "finish_reason": "stop" }
        ]
    });
    let error = chat_to_responses(&chat, "model", &ToolShape::default()).unwrap_err();
    assert_eq!(error.kind(), crate::error::ErrorKind::Upstream);
    assert_eq!(error.code(), "multiple_choices_unsupported");

    let mut stream = ResponsesStream::new("resp_multi".to_string(), "model".to_string());
    let events = stream.push(&json!({
        "choices": [
            { "index": 0, "delta": { "content": "one" }, "finish_reason": "stop" },
            { "index": 1, "delta": { "content": "two" }, "finish_reason": "stop" }
        ]
    }));
    assert_eq!(
        named_events(&events, "response.failed")[0]["response"]["error"]["code"],
        "multiple_choices_unsupported"
    );
}

#[test]
fn chat_completion_aggregation_ignores_whitespace_only_reasoning() {
    assert_eq!(
        reasoning_text(&json!({ "reasoning_content": " ", "content": "ok" })),
        None
    );
}

#[test]
fn usage_prefers_direct_cache_read_over_deepseek_alias() {
    let usage = usage_to_responses(Some(&json!({
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cache_read_input_tokens": 30,
        "prompt_cache_hit_tokens": 60
    })));

    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 30);
    assert_eq!(usage["cache_read_input_tokens"], 30);
}

#[test]
fn usage_maps_deepseek_cache_hit_and_cache_write() {
    let usage = usage_to_responses(Some(&json!({
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "total_tokens": 110,
        "prompt_cache_hit_tokens": 60,
        "prompt_cache_miss_tokens": 40,
        "prompt_tokens_details": {
            "cache_write_tokens": 5
        }
    })));

    assert_eq!(usage["input_tokens"], 100);
    assert_eq!(usage["output_tokens"], 10);
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 60);
    assert_eq!(usage["input_tokens_details"]["cache_write_tokens"], 5);
    assert_eq!(usage["cache_creation_input_tokens"], 5);
}

#[test]
fn usage_fills_missing_details_and_accepts_responses_names() {
    let usage = usage_to_responses(Some(&json!({
        "input_tokens": 7,
        "output_tokens": 4,
        "input_tokens_details": { "cached_tokens": 2 }
    })));

    assert_eq!(usage["input_tokens"], 7);
    assert_eq!(usage["output_tokens"], 4);
    assert_eq!(usage["total_tokens"], 11);
    assert_eq!(usage["input_tokens_details"]["cached_tokens"], 2);
    assert_eq!(usage["output_tokens_details"]["reasoning_tokens"], 0);
}
