use openai_compat::error::{
    normalize_chat_error, normalize_chat_error_text, ChatErrorInfo, CompatError, ErrorKind,
};
use openai_compat::reasoning::reasoning_text;
use openai_compat::roles::{normalize_roles, RoleChanges};
use serde_json::json;

#[test]
fn shared_public_modules_expose_the_supported_api() {
    let error = CompatError::new(
        ErrorKind::InvalidInput,
        "bad_request",
        "invalid_request",
        "bad",
    );
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let upstream = normalize_chat_error(Some(&json!({
        "error": { "message": "broken", "code": "upstream_failed" }
    })));
    let info: ChatErrorInfo = upstream;
    assert_eq!(info.message, "broken");
    assert_eq!(
        normalize_chat_error_text("plain failure").message,
        "plain failure"
    );

    assert_eq!(
        reasoning_text(&json!({ "reasoning_content": "thinking" })).as_deref(),
        Some("thinking")
    );

    let mut request = json!({
        "messages": [{ "role": "developer", "content": "rules" }]
    });
    let changes: RoleChanges = normalize_roles(&mut request);
    assert_eq!(changes.developer_to_system, 1);
    assert!(changes.changed());
}
