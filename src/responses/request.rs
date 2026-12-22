use super::{
    collect_declared_tools, json, translate_tool_choice, translate_tools, DeclaredTools,
    FeatureDiagnostic, ToolShape, Value,
};
use crate::CompatError;

mod compaction;
pub(super) mod history;
mod input;
pub(super) mod message;
pub(super) mod text;

use compaction::rewrite_compaction_items;
use history::{
    collapse_system_messages_to_head, dedupe_function_call_arguments, drop_empty_user_messages,
    preserve_invalid_tool_calls_as_text, repair_tool_pairing,
};
use input::translate_input_items;
use text::translate_text_format;

/// Schema name used when the client asks for structured output without naming it.
const DEFAULT_SCHEMA_NAME: &str = "openai_compat_output_schema";

/// Chat Completions rejects `response_format.json_schema.name` over 64 bytes.
const MAX_SCHEMA_NAME_BYTES: usize = 64;

/// Prompt that replaces a `compaction_trigger` item.
pub(super) const COMPACTION_PROMPT: &str = "\
You are compacting this conversation for an AI coding agent that will continue the work.
Write a dense handoff note covering: the user's goals and constraints, decisions made, \
files and paths touched, commands run and their outcomes, what remains to be done, and \
pitfalls to avoid.
Keep exact identifiers, paths and error strings. Do not call tools. Do not ask questions. \
Output only the note.";

/// Stand-in for a compaction checkpoint this crate cannot read.
pub(super) const COMPACTION_PLACEHOLDER: &str = "\
[The client compacted the earlier conversation into a checkpoint openai-compat cannot read, \
so the summary text is unavailable. Rely on the messages that remain.]";

/// Item types that only exist to carry a compaction checkpoint.
const COMPACTION_ITEM_TYPES: [&str; 3] = ["compaction", "compaction_summary", "context_compaction"];
const EXTENDED_CHAT_FIELDS: [&str; 9] = [
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "metadata",
    "n",
    "presence_penalty",
    "stop",
    "top_logprobs",
    "user",
];
pub(super) const DEGRADED_INPUT_TYPES: [&str; 7] = [
    "local_shell_call",
    "local_shell_call_output",
    "computer_call",
    "computer_call_output",
    "mcp_call",
    "mcp_list_tools",
    "web_search_call",
];

/// Declares which media inputs the target model accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MediaCapabilities {
    supports_image_url: bool,
    supports_file_input: bool,
    supports_audio_input: bool,
}

impl Default for MediaCapabilities {
    fn default() -> Self {
        Self {
            supports_image_url: true,
            supports_file_input: false,
            supports_audio_input: false,
        }
    }
}

impl MediaCapabilities {
    /// Controls whether image URLs are forwarded.
    #[must_use]
    pub fn with_image_url(mut self, enabled: bool) -> Self {
        self.supports_image_url = enabled;
        self
    }

    /// Controls whether file inputs are forwarded.
    #[must_use]
    pub fn with_file_input(mut self, enabled: bool) -> Self {
        self.supports_file_input = enabled;
        self
    }

    /// Controls whether audio inputs are forwarded.
    #[must_use]
    pub fn with_audio_input(mut self, enabled: bool) -> Self {
        self.supports_audio_input = enabled;
        self
    }

    /// Returns whether image URLs are forwarded.
    #[must_use]
    pub fn supports_image_url(self) -> bool {
        self.supports_image_url
    }

    /// Returns whether file inputs are forwarded.
    #[must_use]
    pub fn supports_file_input(self) -> bool {
        self.supports_file_input
    }

    /// Returns whether audio inputs are forwarded.
    #[must_use]
    pub fn supports_audio_input(self) -> bool {
        self.supports_audio_input
    }
}

/// Translation options for Responses-to-Chat conversion.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct TranslationOptions {
    media_capabilities: MediaCapabilities,
    inject_stream_options: bool,
    normalize_system_messages: bool,
}

impl Default for TranslationOptions {
    fn default() -> Self {
        Self {
            media_capabilities: MediaCapabilities::default(),
            inject_stream_options: true,
            normalize_system_messages: true,
        }
    }
}

impl TranslationOptions {
    /// Declares which media inputs the target model accepts.
    #[must_use]
    pub fn new(supports_file_input: bool, supports_audio_input: bool) -> Self {
        Self {
            media_capabilities: MediaCapabilities::default()
                .with_file_input(supports_file_input)
                .with_audio_input(supports_audio_input),
            inject_stream_options: true,
            normalize_system_messages: true,
        }
    }

    /// Returns whether file inputs are forwarded to the target model.
    #[must_use]
    pub fn supports_file_input(self) -> bool {
        self.media_capabilities.supports_file_input()
    }

    /// Returns whether audio inputs are forwarded to the target model.
    #[must_use]
    pub fn supports_audio_input(self) -> bool {
        self.media_capabilities.supports_audio_input()
    }

    /// Replaces the media capability declaration.
    #[must_use]
    pub fn with_media_capabilities(mut self, capabilities: MediaCapabilities) -> Self {
        self.media_capabilities = capabilities;
        self
    }

    /// Returns the media capability declaration.
    #[must_use]
    pub fn media_capabilities(self) -> MediaCapabilities {
        self.media_capabilities
    }

    /// Controls whether streaming requests synthesize `stream_options.include_usage`.
    #[must_use]
    pub fn with_inject_stream_options(mut self, enabled: bool) -> Self {
        self.inject_stream_options = enabled;
        self
    }

    /// Returns whether streaming requests synthesize `stream_options.include_usage`.
    #[must_use]
    pub fn inject_stream_options(self) -> bool {
        self.inject_stream_options
    }

    /// Controls whether system messages are consolidated and relocated.
    #[must_use]
    pub fn with_normalize_system_messages(mut self, enabled: bool) -> Self {
        self.normalize_system_messages = enabled;
        self
    }

    /// Returns whether system messages are consolidated and relocated.
    #[must_use]
    pub fn normalize_system_messages(self) -> bool {
        self.normalize_system_messages
    }
}

/// A fully prepared Responses request.
///
/// The upstream Chat body, reverse tool mapping, diagnostics and unsupported
/// feature list all come from the same parse and tool collection.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreparedResponses {
    chat: Value,
    shape: ToolShape,
    ignored: Vec<String>,
    unsupported: Vec<&'static str>,
    diagnostics: Vec<FeatureDiagnostic>,
}

impl PreparedResponses {
    /// Returns the upstream Chat Completions body.
    #[must_use]
    pub fn chat(&self) -> &Value {
        &self.chat
    }

    /// Consumes the prepared request and returns the upstream Chat body.
    #[must_use]
    pub fn into_chat(self) -> Value {
        self.chat
    }

    /// Returns the reverse tool mapping required by response translation.
    #[must_use]
    pub fn shape(&self) -> &ToolShape {
        &self.shape
    }

    /// Returns accepted Responses features that could not be carried upstream.
    #[must_use]
    pub fn ignored(&self) -> &[String] {
        &self.ignored
    }

    /// Returns accepted but unsupported Responses feature names.
    #[must_use]
    pub fn unsupported(&self) -> &[&'static str] {
        &self.unsupported
    }

    /// Returns non-blocking structured decisions for lifecycle and untranslated
    /// features.
    ///
    /// Blocking features are returned as [`CompatError`] by
    /// [`prepare_responses`] and are therefore not present in a prepared
    /// request. Use [`crate::responses::feature_diagnostics`] when callers need
    /// to inspect every disposition before validation.
    #[must_use]
    pub fn diagnostics(&self) -> &[FeatureDiagnostic] {
        &self.diagnostics
    }
}

/// Translates a Responses request into a Chat Completions request.
///
/// # Errors
///
/// Returns [`crate::ErrorKind::InvalidInput`] when the request is not a JSON
/// object, and [`crate::ErrorKind::NameConflict`] when a declared tool name
/// collides with a reserved name.
pub fn responses_to_chat(request: &Value, want_stream: bool) -> Result<Value, CompatError> {
    responses_to_chat_with_options(request, want_stream, TranslationOptions::default())
}

/// Translates a Responses request with explicit media capabilities.
///
/// # Errors
///
/// Same as [`responses_to_chat`].
pub fn responses_to_chat_with_options(
    request: &Value,
    want_stream: bool,
    options: TranslationOptions,
) -> Result<Value, CompatError> {
    validate_single_choice(request)?;
    let (declared, shape, _diagnostics) = prepare_translation_parts(request, options)?;
    responses_to_chat_with_parts(request, want_stream, options, &declared, &shape)
}

// The translation is a linear protocol pipeline; keeping its ordering visible
// avoids subtly reordering request preparation steps.
#[allow(clippy::too_many_lines)]
fn responses_to_chat_with_parts(
    request: &Value,
    want_stream: bool,
    options: TranslationOptions,
    declared: &DeclaredTools,
    shape: &ToolShape,
) -> Result<Value, CompatError> {
    if !request.is_object() {
        return Err(invalid_input("request body must be a JSON object"));
    }
    // A compaction turn is a summarization request: it must not be able to call
    // tools, so this decision gates the tool fields below.
    let compaction = is_compaction_turn(request);
    let mut messages = Vec::new();
    if let Some(instructions) = request
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
    {
        messages.push(json!({ "role": "system", "content": instructions }));
    }

    match request.get("input") {
        Some(Value::String(text)) if !text.is_empty() => {
            messages.push(json!({ "role": "user", "content": text }));
        }
        Some(Value::Array(items)) => {
            // Compaction items are rewritten before translation so the message
            // state machine never has to know about them.
            let rewritten = rewrite_compaction_items(items);
            translate_input_items(
                rewritten.as_deref().unwrap_or(items),
                &mut messages,
                options,
            );
        }
        _ => {}
    }
    preserve_invalid_tool_calls_as_text(&mut messages);
    dedupe_function_call_arguments(&mut messages);
    if options.normalize_system_messages() {
        messages = collapse_system_messages_to_head(&messages);
    }
    drop_empty_user_messages(&mut messages);
    repair_tool_pairing(&mut messages);

    let mut chat = json!({
        "model": request.get("model").cloned().unwrap_or(Value::Null),
        "messages": messages,
        "stream": want_stream
    });
    if want_stream {
        if options.inject_stream_options() {
            chat["stream_options"] = stream_options(request);
        } else if let Some(Value::Object(object)) = request.get("stream_options") {
            chat["stream_options"] = Value::Object(object.clone());
        }
    }
    if !declared.tools.is_empty() {
        let translated = translate_tools(&declared.tools);
        if !translated.is_empty() {
            chat["tools"] = Value::Array(translated);
        }
    }
    for (destination, source) in [
        ("max_tokens", "max_output_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("seed", "seed"),
    ] {
        if let Some(value) = request.get(source).filter(|value| !value.is_null()) {
            chat[destination] = value.clone();
        }
    }
    if let Some(effort) = request
        .pointer("/reasoning/effort")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
    {
        chat["reasoning_effort"] = json!(effort);
    }
    if !compaction {
        if let Some(value) = request
            .get("parallel_tool_calls")
            .filter(|value| !value.is_null())
        {
            chat["parallel_tool_calls"] = value.clone();
        }
    }
    for field in ["prompt_cache_key", "service_tier"] {
        if let Some(value) = request.get(field).filter(|value| !value.is_null()) {
            chat[field] = value.clone();
        }
    }
    for field in EXTENDED_CHAT_FIELDS {
        if let Some(value) = request.get(field).filter(|value| !value.is_null()) {
            chat[field] = value.clone();
        }
    }
    if !compaction {
        if let Some(choice) = translate_tool_choice(request.get("tool_choice"), shape) {
            chat["tool_choice"] = choice;
        }
        if let Some(format) = translate_text_format(request) {
            chat["response_format"] = format;
        }
    }
    let has_tools = chat
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty());
    if !has_tools {
        if let Some(object) = chat.as_object_mut() {
            object.remove("tool_choice");
            object.remove("parallel_tool_calls");
        }
    }
    let _ = crate::chat::normalize_roles(&mut chat);
    Ok(chat)
}

/// Builds the upstream Chat request, reverse tool shape and diagnostics once.
///
/// Callers that translate a Responses request should prefer this entry point over
/// calling [`responses_to_chat_with_options`] and [`ToolShape::from_request`]
/// separately.
///
/// # Errors
///
/// Same as [`responses_to_chat_with_options`].
pub fn prepare_responses(
    request: &Value,
    want_stream: bool,
    options: TranslationOptions,
) -> Result<PreparedResponses, CompatError> {
    validate_single_choice(request)?;
    let (declared, shape, diagnostics) = prepare_translation_parts(request, options)?;
    let chat = responses_to_chat_from_declared(request, want_stream, options, &declared, &shape)?;
    let ignored =
        crate::responses::diagnostics::ignored_feature_details_from_diagnostics(&diagnostics);
    let unsupported = unsupported_feature_names(request);
    Ok(PreparedResponses {
        chat,
        shape,
        ignored,
        unsupported,
        diagnostics,
    })
}

fn prepare_translation_parts(
    request: &Value,
    options: TranslationOptions,
) -> Result<(DeclaredTools, ToolShape, Vec<FeatureDiagnostic>), CompatError> {
    let declared = collect_declared_tools(request);
    validate_declared_tools(&declared)?;
    let shape = ToolShape::from_declared(&declared.tools);
    let diagnostics = crate::responses::diagnostics::feature_diagnostics_from_declared(
        request, options, &declared,
    );
    validate_blocking_diagnostics(&diagnostics)?;
    Ok((declared, shape, diagnostics))
}

fn validate_blocking_diagnostics(diagnostics: &[FeatureDiagnostic]) -> Result<(), CompatError> {
    let Some(diagnostic) = diagnostics.iter().find(|diagnostic| diagnostic.blocking) else {
        return Ok(());
    };
    Err(CompatError::new(
        crate::ErrorKind::InvalidInput,
        "unsupported_feature",
        "invalid_request_error",
        diagnostic.reason.clone(),
    )
    .with_param(diagnostic.feature.clone()))
}

fn validate_declared_tools(declared: &DeclaredTools) -> Result<(), CompatError> {
    if let Some(conflict) = declared.reserved_conflicts.first() {
        return Err(CompatError::new(
            crate::ErrorKind::NameConflict,
            "tool_name_conflict",
            "invalid_request_error",
            format!("tool name conflicts with a name reserved by openai-compat: {conflict}"),
        ));
    }
    Ok(())
}

fn validate_single_choice(request: &Value) -> Result<(), CompatError> {
    if let Some(n) = request.get("n").filter(|value| !value.is_null()) {
        if n.as_u64() != Some(1) {
            return Err(
                invalid_input("Responses compatibility translation supports only n = 1")
                    .with_param("n"),
            );
        }
    }
    Ok(())
}

fn responses_to_chat_from_declared(
    request: &Value,
    want_stream: bool,
    options: TranslationOptions,
    declared: &DeclaredTools,
    shape: &ToolShape,
) -> Result<Value, CompatError> {
    responses_to_chat_with_parts(request, want_stream, options, declared, shape)
}

fn invalid_input(message: impl Into<String>) -> CompatError {
    CompatError::new(
        crate::ErrorKind::InvalidInput,
        "invalid_request",
        "invalid_request_error",
        message,
    )
}

/// Builds the upstream `stream_options`, asking for usage when the caller did
/// not decide otherwise.
///
/// Responses clients always expect a `usage` object, while Chat only reports it
/// for streaming responses when asked. Caller-supplied options are carried over
/// untouched; only a missing or `null` `include_usage` is filled in, so an
/// explicit choice is never overridden.
fn stream_options(request: &Value) -> Value {
    let mut options = match request.get("stream_options") {
        Some(Value::Object(object)) => object.clone(),
        _ => serde_json::Map::new(),
    };
    if options.get("include_usage").is_none_or(Value::is_null) {
        options.insert("include_usage".to_string(), Value::Bool(true));
    }
    Value::Object(options)
}

/// Whether this request asks for a compaction checkpoint.
///
/// `collect_declared_tools` returns nothing for such a turn, so neither the
/// upstream tool list nor the reverse name map can leak tools into a summary.
pub(super) fn is_compaction_turn(request: &Value) -> bool {
    request
        .get("input")
        .and_then(Value::as_array)
        .is_some_and(|items| {
            items
                .iter()
                .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction_trigger"))
        })
}

/// Lists accepted-but-unsupported Responses features for compatibility logging.
///
/// These names describe features the client asked for that this crate cannot
/// honour, so a caller can record the degradation.
#[must_use]
pub fn unsupported_feature_names(request: &Value) -> Vec<&'static str> {
    let mut features = Vec::new();
    if request.get("previous_response_id").is_some() {
        features.push("previous_response_id");
    }
    features
}

/// Input item types `translate_input_items` knows how to carry.
///
/// Diagnostics compares against this list, and a table-driven test keeps it in
/// sync with the `match` arms so a newly handled item cannot keep being
/// reported as dropped.
pub(super) const HANDLED_INPUT_TYPES: &[&str] = &[
    "message",
    "reasoning",
    "function_call",
    "custom_tool_call",
    "tool_search_call",
    "function_call_output",
    "custom_tool_call_output",
    "additional_tools",
    "tool_search_output",
    "compaction",
    "compaction_summary",
    "context_compaction",
    "compaction_trigger",
    "local_shell_call",
    "local_shell_call_output",
    "computer_call",
    "computer_call_output",
    "mcp_call",
    "mcp_list_tools",
    "web_search_call",
    "input_text",
    "input_image",
    "input_file",
    "input_audio",
];

pub(super) fn is_handled_input_type(name: &str) -> bool {
    HANDLED_INPUT_TYPES.contains(&name)
}
