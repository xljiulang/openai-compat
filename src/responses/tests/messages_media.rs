use super::*;

fn tool_output_request(output: &Value) -> Value {
    json!({
        "model": "model",
        "input": [
            {
                "type": "function_call",
                "call_id": "call_media",
                "name": "read",
                "arguments": "{}"
            },
            {
                "type": "function_call_output",
                "call_id": "call_media",
                "output": output
            }
        ]
    })
}

#[test]
fn multimodal_system_content_and_input_image_objects_survive_translation() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "developer",
            "content": [
                { "type": "input_text", "text": "rules" },
                { "type": "input_image", "image_url": { "url": "https://example.test/a.png", "detail": "high" } }
            ]
        }]
    });
    let chat = responses_to_chat(&request, false).unwrap();
    assert_eq!(chat["messages"][0]["role"], "system");
    assert_eq!(
        chat["messages"][0]["content"][1]["image_url"]["url"],
        "https://example.test/a.png"
    );

    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_image", "file_id": "file_123" }]
        }]
    });
    let chat = responses_to_chat(&request, false).unwrap();
    assert!(chat["messages"][0]["content"]
        .as_str()
        .is_some_and(|text| text.contains("file_id")));
    assert!(ignored_feature_details(&request)
        .contains(&"content.part_degraded:input_image_file_id".to_string()));
}

#[test]
fn image_file_id_is_never_forwarded_as_a_chat_url() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{
                "type": "input_image",
                "file_id": "file_123"
            }]
        }]
    });
    let prepared = prepare_responses(&request, false, TranslationOptions::default()).unwrap();
    let content = prepared.chat()["messages"][0]["content"].as_str().unwrap();

    assert!(content.contains("file_123"));
    assert!(!content.contains("image_url"));
    assert!(prepared.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "media:image_file_id"
            && diagnostic.disposition == FeatureDisposition::Degraded
    }));
}

#[test]
fn disabled_image_capability_omits_tool_output_object_images() {
    let request = tool_output_request(&json!([{
        "type": "input_image",
        "image_url": { "url": "https://example.test/tool.png" }
    }]));
    let options = TranslationOptions::default()
        .with_media_capabilities(MediaCapabilities::default().with_image_url(false));

    let prepared = prepare_responses(&request, false, options).unwrap();
    let serialized = prepared.chat().to_string();
    assert!(!serialized.contains("image_url"));
    assert!(!serialized.contains("https://example.test/tool.png"));
    assert!(serialized.contains("image input omitted"));
    assert!(prepared
        .chat()
        .pointer("/messages/1/tool_call_id")
        .is_some());
    assert!(prepared.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "media:image_url"
            && diagnostic.reason == "tool.output:input_image_url_unsupported"
    }));
}

#[test]
fn disabled_image_capability_omits_tool_output_data_urls() {
    let data_url = format!("data:image/png;base64,{}", "A".repeat(8 * 1024));
    let request = tool_output_request(&Value::String(data_url));
    let options = TranslationOptions::default()
        .with_media_capabilities(MediaCapabilities::default().with_image_url(false));

    let prepared = prepare_responses(&request, false, options).unwrap();
    let serialized = prepared.chat().to_string();
    assert!(!serialized.contains("data:image"));
    assert!(serialized.contains("image input omitted"));
    assert!(prepared.diagnostics().iter().any(|diagnostic| {
        diagnostic.feature == "media:image_url"
            && diagnostic.reason == "tool.output:input_image_url_unsupported"
    }));
}

#[test]
fn media_capabilities_have_expected_defaults_and_legacy_constructor() {
    let default = MediaCapabilities::default();
    assert!(default.supports_image_url());
    assert!(!default.supports_file_input());
    assert!(!default.supports_audio_input());

    let options = TranslationOptions::new(true, true);
    assert!(options.media_capabilities().supports_image_url());
    assert!(options.supports_file_input());
    assert!(options.supports_audio_input());
}

#[test]
fn keeps_image_only_user_message() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_image", "image_url": "https://example.test/a.png" }]
        }]
    });

    let chat = responses_to_chat(&request, false).unwrap();

    let messages = chat["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0]["content"][0]["type"], "image_url");
}

#[test]
fn maps_top_level_input_file_item() {
    let request = json!({
        "model": "model",
        "input": [{
            "type": "input_file",
            "filename": "report.pdf",
            "file_data": "data:application/pdf;base64,AA=="
        }]
    });

    let chat =
        responses_to_chat_with_options(&request, false, TranslationOptions::new(true, false))
            .unwrap();

    assert_eq!(chat["messages"][0]["role"], "user");
    assert_eq!(chat["messages"][0]["content"][0]["type"], "file");
}
