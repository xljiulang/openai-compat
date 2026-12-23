use super::*;

#[test]
fn reports_known_unhandled_request_fields_without_duplicate_previous_response_id() {
    let request = json!({
        "input": "hello",
        "include": ["file_search_call.results"],
        "store": false,
        "truncation": "auto",
        "background": null,
        "conversation": "conv_1",
        "safety_identifier": "safe_1",
        "max_tool_calls": 2,
        "prompt": { "id": "prompt_1" },
        "previous_response_id": "resp_old"
    });

    let details = ignored_feature_details(&request);
    for field in [
        "include",
        "store",
        "truncation",
        "conversation",
        "safety_identifier",
        "max_tool_calls",
        "prompt",
    ] {
        assert!(
            details.contains(&format!("request.field:{field}")),
            "missing diagnostic for {field}: {details:?}"
        );
    }
    assert!(!details.contains(&"request.field:background".to_string()));
    assert!(!details.contains(&"request.field:previous_response_id".to_string()));
}

#[test]
fn reports_unknown_text_format_type() {
    let request = json!({
        "input": "hi",
        "text": { "format": { "type": "json_schema" } }
    });

    let chat = responses_to_chat(&request, false).unwrap();

    assert!(chat.get("response_format").is_none());
    assert_eq!(
        ignored_feature_details(&request),
        ["text.format.type:json_schema_without_schema"]
    );
}

#[test]
fn reports_nothing_for_fully_translated_request() {
    let request = json!({
        "instructions": "be brief",
        "input": [
            { "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hi" }] },
            { "type": "reasoning", "summary": [{ "type": "summary_text", "text": "thinking" }] },
            { "type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "c1", "output": "ok" },
            {
                "type": "message",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "done" }]
            }
        ],
        "tools": [{
            "type": "namespace",
            "name": "ns",
            "tools": [{ "type": "function", "name": "exec" }]
        }]
    });

    assert_eq!(ignored_feature_details(&request), Vec::<String>::new());
}

#[test]
fn reports_ignored_input_items_and_content_parts() {
    let request = json!({
        "input": [
            { "type": "web_search_call" },
            "not-an-object",
            { "no_type": true },
            {
                "type": "message",
                "role": "user",
                "content": [
                    { "type": "input_audio", "input_audio": { "data": "x" } },
                    { "type": "input_text", "text": "kept" }
                ]
            },
            { "type": "web_search_call" }
        ]
    });

    let details = ignored_feature_details(&request);

    assert_eq!(
        details,
        [
            "content.part:input_audio_unsupported",
            "input.item:non_object",
            "input.item:none",
            "input.item_degraded:web_search_call"
        ]
    );
}

#[test]
fn file_and_audio_capabilities_control_forwarding_and_diagnostics() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_file", "filename": "a.txt", "file_data": "abc" },
                { "type": "input_audio", "input_audio": { "data": "AAAA", "format": "wav" } }
            ]
        }]
    });
    let supported = TranslationOptions::new(true, true);
    let prepared = prepare_responses(&request, false, supported).unwrap();
    let content = prepared.chat()["messages"][0]["content"]
        .as_array()
        .unwrap();
    assert_eq!(content[0]["type"], "file");
    assert_eq!(content[1]["type"], "input_audio");

    let unsupported = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    let text = unsupported.chat()["messages"][0]["content"]
        .as_str()
        .unwrap();
    assert!(text.contains("file attachment omitted"));
    assert!(text.contains("audio attachment omitted"));
    assert!(unsupported.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "media:file_input"
            && diagnostic.disposition == FeatureDisposition::Degraded
    }));
    assert!(unsupported.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "media:audio_input"
            && diagnostic.disposition == FeatureDisposition::Degraded
    }));
}

#[test]
fn image_url_can_be_disabled_with_a_structured_diagnostic() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{
                "type": "input_image",
                "image_url": "https://example.test/image.png"
            }]
        }]
    });
    let options = TranslationOptions::default()
        .with_media_capabilities(MediaCapabilities::default().with_image_url(false));
    let prepared = prepare_responses(&request, false, options).unwrap();
    let content = prepared.chat()["messages"][0]["content"].as_str().unwrap();

    assert!(content.contains("[image input omitted"));
    assert!(prepared.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "media:image_url"
            && diagnostic.disposition == FeatureDisposition::Degraded
            && !diagnostic.blocking
    }));
}

#[test]
fn hosted_orphan_output_is_preserved_and_diagnosed() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "computer_call_output",
            "call_id": "missing_call",
            "output": { "result": "ok" }
        }]
    });
    let prepared = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    let message = prepared.chat()["messages"][0]["content"].as_str().unwrap();

    assert!(message.contains("type=computer_call_output"));
    assert!(message.contains("\"call_id\":\"missing_call\""));
    assert!(prepared.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "hosted:computer_call_output"
            && diagnostic.disposition == FeatureDisposition::Degraded
            && !diagnostic.blocking
    }));
    assert!(prepared.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "hosted:orphan_output"
            && diagnostic.disposition == FeatureDisposition::Degraded
    }));
}

#[test]
fn null_lifecycle_fields_do_not_create_diagnostics_or_rejections() {
    let request = json!({
        "model": "model",
        "background": null,
        "previous_response_id": null,
        "max_tool_calls": null,
        "conversation": null
    });
    let prepared = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    assert_eq!(prepared.diagnostics(), []);
}

#[test]
fn blocking_lifecycle_features_return_structured_unsupported_errors() {
    for (field, value) in [
        ("background", json!(true)),
        ("previous_response_id", json!("resp_old")),
        ("max_tool_calls", json!(2)),
    ] {
        let request = json!({
            "model": "model",
            field: value
        });
        let prepared_error =
            prepare_responses(&request, false, TranslationOptions::default()).unwrap_err();
        let translated_error = responses_to_chat(&request, false).unwrap_err();
        for error in [prepared_error, translated_error] {
            assert_eq!(error.code(), "unsupported_feature");
            assert_eq!(error.error_type(), "invalid_request_error");
            assert_eq!(error.param(), Some(field));
        }
    }
}

#[test]
fn prepared_responses_exposes_structured_lifecycle_diagnostics() {
    let request = json!({
        "model": "model",
        "store": true,
        "conversation": "conv_1",
        "truncation": "auto",
        "include": ["message.output_text.logprobs"],
        "prompt": { "id": "prompt_1" },
        "safety_identifier": "user-1"
    });
    let prepared = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    let diagnostics = prepared.diagnostics();

    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.feature == "store"
            && diagnostic.disposition == FeatureDisposition::Ignored
            && !diagnostic.blocking
    }));
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.feature == "conversation"
            && diagnostic.disposition == FeatureDisposition::Degraded
    }));
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.feature == "truncation" && diagnostic.disposition == FeatureDisposition::Degraded
    }));
    assert!(diagnostics.iter().any(|diagnostic| {
        diagnostic.feature == "prompt" && diagnostic.disposition == FeatureDisposition::Degraded
    }));
    assert!(prepared
        .ignored()
        .iter()
        .any(|detail| detail == "request.field:conversation"));
}

#[test]
fn reports_unsupported_responses_features_without_rejecting_them() {
    let request = json!({
        "previous_response_id": "resp_old",
        "text": { "format": { "type": "json_schema" } },
        "input": [{ "type": "mcp_call" }]
    });

    // `text.format` is translated now, so only a format this layer cannot
    // carry (no schema) shows up as an ignored detail.
    assert_eq!(
        unsupported_feature_names(&request),
        ["previous_response_id"]
    );
    assert_eq!(
        ignored_feature_details(&request),
        [
            "input.item_degraded:mcp_call",
            "text.format.type:json_schema_without_schema"
        ]
    );
}

#[test]
fn maps_supported_file_and_audio_parts() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_file",
                    "filename": "report.pdf",
                    "file_data": "data:application/pdf;base64,AA=="
                },
                {
                    "type": "input_audio",
                    "input_audio": { "data": "AAAA", "format": "wav" }
                }
            ]
        }]
    });

    let chat = responses_to_chat_with_options(&request, false, TranslationOptions::new(true, true))
        .unwrap();
    let content = chat["messages"][0]["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "file");
    assert_eq!(content[0]["file"]["filename"], "report.pdf");
    assert_eq!(
        content[0]["file"]["file_data"],
        "data:application/pdf;base64,AA=="
    );
    assert_eq!(content[1]["type"], "input_audio");
    assert_eq!(content[1]["input_audio"]["format"], "wav");
}

#[test]
fn degrades_file_and_audio_parts_when_model_capabilities_are_absent() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_text", "text": "inspect" },
                {
                    "type": "input_file",
                    "filename": "report.pdf",
                    "file_data": "data:application/pdf;base64,AA=="
                },
                {
                    "type": "input_audio",
                    "input_audio": { "data": "AAAA", "format": "wav" }
                }
            ]
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();
    let content = chat["messages"][0]["content"].as_str().unwrap();
    assert!(content.contains("file attachment omitted"));
    assert!(content.contains("report.pdf"));
    assert!(content.contains("audio attachment omitted"));
    let details = ignored_feature_details_with_options(&request, TranslationOptions::default());
    assert!(details.contains(&"content.part:input_file_unsupported".to_string()));
    assert!(details.contains(&"content.part:input_audio_unsupported".to_string()));
}

#[test]
fn structured_diagnostics_are_sorted_and_deduplicated_across_tool_carriers() {
    let request = json!({
        "model": "model",
        "store": false,
        "tools": [{ "type": "web_search" }],
        "input": [{
            "type": "additional_tools",
            "tools": [{ "type": "web_search" }]
        }, {
            "type": "tool_search_output",
            "tools": [{ "type": "web_search" }]
        }]
    });

    let diagnostics = feature_diagnostics(&request);

    assert!(diagnostics
        .windows(2)
        .all(|pair| pair[0].feature <= pair[1].feature));
    assert_eq!(
        diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.feature == "hosted:web_search")
            .count(),
        1
    );
    assert_eq!(
        diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.feature == "store")
            .count(),
        1
    );
}

#[test]
fn unknown_text_bearing_content_parts_are_diagnosed() {
    let request = json!({
        "input": [{
            "type": "message",
            "role": "user",
            "content": [
                { "type": "input_text", "text": "known input" },
                { "type": "output_text", "text": "known output" },
                { "type": "refusal", "refusal": "known refusal", "text": "extra" },
                { "type": "input_video", "text": "unsupported video text" },
                { "type": "input_file", "filename": "a.txt", "text": "extra metadata" }
            ]
        }]
    });

    let details = ignored_feature_details(&request);
    assert!(details.contains(&"content.part:input_video".to_string()));
    assert!(details.contains(&"content.part:input_file_unsupported".to_string()));
    assert!(!details.iter().any(|detail| detail.contains("input_text")));
    assert!(!details.iter().any(|detail| detail.contains("output_text")));
    assert!(!details.iter().any(|detail| detail.contains("refusal")));
}
