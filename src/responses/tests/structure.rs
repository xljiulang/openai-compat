const CHAT_SOURCES: [(&str, &str); 4] = [
    ("chat/mod.rs", include_str!("../../chat/mod.rs")),
    (
        "chat/accumulator.rs",
        include_str!("../../chat/accumulator.rs"),
    ),
    ("chat/request.rs", include_str!("../../chat/request.rs")),
    ("chat/sse.rs", include_str!("../../chat/sse.rs")),
];

const RESPONSES_SOURCES: [(&str, &str); 18] = [
    ("responses/mod.rs", include_str!("../../responses/mod.rs")),
    (
        "responses/canonical.rs",
        include_str!("../../responses/canonical.rs"),
    ),
    (
        "responses/diagnostics.rs",
        include_str!("../../responses/diagnostics.rs"),
    ),
    (
        "responses/events.rs",
        include_str!("../../responses/events.rs"),
    ),
    (
        "responses/inline_think.rs",
        include_str!("../../responses/inline_think.rs"),
    ),
    (
        "responses/media.rs",
        include_str!("../../responses/media.rs"),
    ),
    (
        "responses/normalize.rs",
        include_str!("../../responses/normalize.rs"),
    ),
    (
        "responses/request.rs",
        include_str!("../../responses/request.rs"),
    ),
    (
        "responses/request/compaction.rs",
        include_str!("../../responses/request/compaction.rs"),
    ),
    (
        "responses/request/history.rs",
        include_str!("../../responses/request/history.rs"),
    ),
    (
        "responses/request/input.rs",
        include_str!("../../responses/request/input.rs"),
    ),
    (
        "responses/request/message.rs",
        include_str!("../../responses/request/message.rs"),
    ),
    (
        "responses/request/text.rs",
        include_str!("../../responses/request/text.rs"),
    ),
    (
        "responses/response.rs",
        include_str!("../../responses/response.rs"),
    ),
    (
        "responses/state.rs",
        include_str!("../../responses/state.rs"),
    ),
    (
        "responses/state/message.rs",
        include_str!("../../responses/state/message.rs"),
    ),
    (
        "responses/state/response.rs",
        include_str!("../../responses/state/response.rs"),
    ),
    (
        "responses/state/tool.rs",
        include_str!("../../responses/state/tool.rs"),
    ),
];

const SHARED_SOURCES: [(&str, &str); 3] = [
    ("error.rs", include_str!("../../error.rs")),
    ("reasoning.rs", include_str!("../../reasoning.rs")),
    ("roles.rs", include_str!("../../roles.rs")),
];

const ROOT_SOURCE: &str = include_str!("../../lib.rs");

fn assert_sources_exclude(sources: &[(&str, &str)], forbidden: &str) {
    for (name, source) in sources {
        assert!(
            !source.contains(forbidden),
            "{name} must not reference {forbidden}"
        );
    }
}

#[test]
fn chat_does_not_depend_on_responses() {
    assert_sources_exclude(&CHAT_SOURCES, "crate::responses");
}

#[test]
fn responses_does_not_depend_on_chat() {
    assert_sources_exclude(&RESPONSES_SOURCES, "crate::chat");
}

#[test]
fn shared_modules_do_not_depend_on_protocol_modules() {
    assert_sources_exclude(&SHARED_SOURCES, "crate::chat");
    assert_sources_exclude(&SHARED_SOURCES, "crate::responses");
}

#[test]
fn protocol_modules_do_not_reexport_shared_api() {
    for source in [ROOT_SOURCE, CHAT_SOURCES[0].1, RESPONSES_SOURCES[0].1] {
        assert!(!source.contains("pub use crate::"));
    }
}

#[test]
fn compatibility_error_is_owned_by_the_error_module() {
    assert!(!ROOT_SOURCE.contains("pub struct CompatError"));
    assert!(!ROOT_SOURCE.contains("pub enum ErrorKind"));
    assert!(!ROOT_SOURCE.contains("pub type ChatError"));
    assert!(SHARED_SOURCES[0].1.contains("pub struct CompatError"));
    assert!(SHARED_SOURCES[0].1.contains("pub enum ErrorKind"));
}
