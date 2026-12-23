//! Structured observability for Responses features changed by translation.
//!
//! The request is scanned once. Disposition sorting, compatibility string
//! projections, validation and host logging all consume the same structured
//! decisions.

use super::media::contains_unsupported_tool_image;
use super::request::text::text_format_kind;
use super::request::{is_compaction_turn, is_handled_input_type};
use super::tools::ToolNote;
use super::{collect_declared_tools, DeclaredTools, TranslationOptions, Value};
use crate::reasoning::{ReasoningState, REASONING_STATE_FIELD};

/// How a Responses feature was handled by the Chat translation layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FeatureDisposition {
    /// The feature was forwarded to the Chat request.
    Forwarded,
    /// The feature was accepted but intentionally omitted.
    Ignored,
    /// The feature was accepted with reduced semantics.
    Degraded,
    /// The feature prevents a safe translation.
    Rejected,
}

/// Structured explanation for a Responses feature decision.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct FeatureDiagnostic {
    /// Stable feature or field name.
    pub feature: String,
    /// Translation decision.
    pub disposition: FeatureDisposition,
    /// Human-readable explanation.
    pub reason: String,
    /// Whether the feature blocks request translation.
    pub blocking: bool,
}

/// Content part types `message_content` carries into the Chat message.
const HANDLED_CONTENT_PARTS: [&str; 6] = [
    "input_text",
    "output_text",
    "input_image",
    "input_file",
    "input_audio",
    "refusal",
];

const UNHANDLED_REQUEST_FIELDS: [&str; 8] = [
    "include",
    "store",
    "truncation",
    "background",
    "conversation",
    "safety_identifier",
    "max_tool_calls",
    "prompt",
];

/// Lists, in a stable order, everything the translation layer accepted but
/// could not carry into the Chat request.
#[must_use]
pub fn ignored_feature_details(request: &Value) -> Vec<String> {
    ignored_feature_details_with_options(request, TranslationOptions::default())
}

/// Lists dropped features while honouring the caller's media capabilities.
#[must_use]
pub fn ignored_feature_details_with_options(
    request: &Value,
    options: TranslationOptions,
) -> Vec<String> {
    let declared = collect_declared_tools(request);
    ignored_feature_details_from_declared(request, options, &declared)
}

/// Lists structured decisions for lifecycle and untranslated Responses
/// features.
#[must_use]
pub fn feature_diagnostics(request: &Value) -> Vec<FeatureDiagnostic> {
    feature_diagnostics_with_options(request, TranslationOptions::default())
}

/// Lists structured feature decisions while honoring media capabilities.
#[must_use]
pub fn feature_diagnostics_with_options(
    request: &Value,
    options: TranslationOptions,
) -> Vec<FeatureDiagnostic> {
    let declared = collect_declared_tools(request);
    feature_diagnostics_from_declared(request, options, &declared)
}

pub(super) fn feature_diagnostics_from_declared(
    request: &Value,
    options: TranslationOptions,
    declared: &DeclaredTools,
) -> Vec<FeatureDiagnostic> {
    let mut diagnostics = Vec::new();
    collect_request_fields(request, &mut diagnostics);
    collect_input_items(request, &mut diagnostics, options);
    collect_content_parts(request, &mut diagnostics, options);
    collect_tool_output_images(request, &mut diagnostics, options);
    collect_tool_notes(declared, &mut diagnostics);
    collect_text_format(request, &mut diagnostics);
    if is_compaction_turn(request) && request.get("tools").is_some() {
        diagnostics.push(FeatureDiagnostic {
            feature: "tools.suppressed_by_compaction".to_string(),
            disposition: FeatureDisposition::Ignored,
            reason: "tools.suppressed_by_compaction".to_string(),
            blocking: false,
        });
    }
    diagnostics.extend(lifecycle_diagnostics(request));
    if let Some(diagnostic) = hosted_orphan_diagnostic(request) {
        diagnostics.push(diagnostic);
    }
    normalize_diagnostics(diagnostics)
}

fn collect_tool_output_images(
    request: &Value,
    diagnostics: &mut Vec<FeatureDiagnostic>,
    options: TranslationOptions,
) {
    let Some(items) = request.get("input").and_then(Value::as_array) else {
        return;
    };
    if items.iter().any(|item| {
        matches!(
            item.get("type").and_then(Value::as_str),
            Some("function_call_output" | "custom_tool_call_output")
        ) && item
            .get("output")
            .is_some_and(|output| contains_unsupported_tool_image(output, options, 0))
    }) {
        diagnostics.push(media_degraded(
            "input_image_url_unsupported",
            "tool.output:input_image_url_unsupported",
        ));
    }
}

pub(super) fn ignored_feature_details_from_diagnostics(
    diagnostics: &[FeatureDiagnostic],
) -> Vec<String> {
    let mut details = diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.disposition != FeatureDisposition::Forwarded)
        .filter(|diagnostic| {
            diagnostic.disposition != FeatureDisposition::Rejected
                || UNHANDLED_REQUEST_FIELDS.contains(&diagnostic.feature.as_str())
        })
        .map(|diagnostic| {
            if diagnostic.disposition == FeatureDisposition::Rejected {
                format!("request.field:{}", diagnostic.feature)
            } else {
                diagnostic.reason.clone()
            }
        })
        .collect::<Vec<_>>();
    details.sort();
    details.dedup();
    details
}

pub(super) fn ignored_feature_details_from_declared(
    request: &Value,
    options: TranslationOptions,
    declared: &DeclaredTools,
) -> Vec<String> {
    let diagnostics = feature_diagnostics_from_declared(request, options, declared);
    ignored_feature_details_from_diagnostics(&diagnostics)
}

fn ignored(feature: impl Into<String>, reason: impl Into<String>) -> FeatureDiagnostic {
    FeatureDiagnostic {
        feature: feature.into(),
        disposition: FeatureDisposition::Ignored,
        reason: reason.into(),
        blocking: false,
    }
}

fn degraded(feature: impl Into<String>, reason: impl Into<String>) -> FeatureDiagnostic {
    FeatureDiagnostic {
        feature: feature.into(),
        disposition: FeatureDisposition::Degraded,
        reason: reason.into(),
        blocking: false,
    }
}

fn rejected(feature: impl Into<String>, reason: impl Into<String>) -> FeatureDiagnostic {
    FeatureDiagnostic {
        feature: feature.into(),
        disposition: FeatureDisposition::Rejected,
        reason: reason.into(),
        blocking: true,
    }
}

fn collect_request_fields(request: &Value, diagnostics: &mut Vec<FeatureDiagnostic>) {
    for field in UNHANDLED_REQUEST_FIELDS {
        if request.get(field).is_some_and(|value| !value.is_null()) {
            let reason = format!("request.field:{field}");
            let diagnostic = match field {
                "conversation" | "truncation" | "prompt" => degraded(field, reason),
                _ => ignored(field, reason),
            };
            diagnostics.push(diagnostic);
        }
    }
}

fn collect_input_items(
    request: &Value,
    diagnostics: &mut Vec<FeatureDiagnostic>,
    options: TranslationOptions,
) {
    let Some(items) = request.get("input").and_then(Value::as_array) else {
        return;
    };
    for item in items {
        let Some(object) = item.as_object() else {
            diagnostics.push(ignored("non_object", "input.item:non_object"));
            continue;
        };
        match object.get("type").and_then(Value::as_str) {
            Some(name) => {
                if !is_handled_input_type(name) {
                    diagnostics.push(ignored(name, format!("input.item:{name}")));
                } else if name == "reasoning" && object.contains_key(REASONING_STATE_FIELD) {
                    match object
                        .get(REASONING_STATE_FIELD)
                        .and_then(ReasoningState::from_extension)
                    {
                        Some(_) => diagnostics.push(FeatureDiagnostic {
                            feature: "reasoning.state".to_string(),
                            disposition: FeatureDisposition::Forwarded,
                            reason: "reasoning.state:preserved".to_string(),
                            blocking: false,
                        }),
                        None => {
                            diagnostics.push(ignored("reasoning.state", "reasoning.state:invalid"));
                        }
                    }
                } else if name == "input_file" && !options.supports_file_input() {
                    diagnostics.push(media_diagnostic(
                        "input_file_unsupported",
                        "input.item_degraded:input_file_unsupported",
                    ));
                } else if name == "input_audio" && !options.supports_audio_input() {
                    diagnostics.push(media_diagnostic(
                        "input_audio_unsupported",
                        "input.item_degraded:input_audio_unsupported",
                    ));
                } else if name == "input_image"
                    && object.get("image_url").is_none_or(Value::is_null)
                {
                    if object.get("file_id").and_then(Value::as_str).is_some() {
                        diagnostics.push(media_diagnostic(
                            "input_image_file_id",
                            "input.item_degraded:input_image_file_id",
                        ));
                    } else {
                        diagnostics.push(ignored(
                            "input_image_unavailable",
                            "input.item_degraded:input_image_unavailable",
                        ));
                    }
                } else if name == "input_image"
                    && !options.media_capabilities().supports_image_url()
                {
                    diagnostics.push(media_diagnostic(
                        "input_image_url_unsupported",
                        "input.item_degraded:input_image_url_unsupported",
                    ));
                } else if super::request::DEGRADED_INPUT_TYPES.contains(&name) {
                    diagnostics.push(media_degraded(name, &format!("input.item_degraded:{name}")));
                }
            }
            // An item without a type is treated as a message only when it
            // carries a role, matching the fallback in `translate_input_items`.
            None if !object.contains_key("role") => {
                diagnostics.push(ignored("none", "input.item:none"));
            }
            None => {}
        }
    }
}

fn collect_content_parts(
    request: &Value,
    diagnostics: &mut Vec<FeatureDiagnostic>,
    options: TranslationOptions,
) {
    let Some(items) = request.get("input").and_then(Value::as_array) else {
        return;
    };
    for item in items {
        let Some(parts) = item.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            if matches!(
                part.get("type").and_then(Value::as_str),
                Some("input_text" | "output_text" | "refusal")
            ) {
                continue;
            }
            match part.get("type").and_then(Value::as_str) {
                Some("input_file") if !options.supports_file_input() => {
                    diagnostics.push(media_degraded(
                        "input_file_unsupported",
                        "content.part:input_file_unsupported",
                    ));
                }
                Some("input_audio") if !options.supports_audio_input() => {
                    diagnostics.push(media_degraded(
                        "input_audio_unsupported",
                        "content.part:input_audio_unsupported",
                    ));
                }
                Some("input_image") if part.get("image_url").is_none_or(Value::is_null) => {
                    if part.get("file_id").and_then(Value::as_str).is_some() {
                        diagnostics.push(media_degraded(
                            "input_image_file_id",
                            "content.part_degraded:input_image_file_id",
                        ));
                    } else {
                        diagnostics.push(media_degraded(
                            "input_image_unavailable",
                            "content.part_degraded:input_image_unavailable",
                        ));
                    }
                }
                Some("input_image") if !options.media_capabilities().supports_image_url() => {
                    diagnostics.push(media_degraded(
                        "input_image_url_unsupported",
                        "content.part:input_image_url_unsupported",
                    ));
                }
                Some(name) if HANDLED_CONTENT_PARTS.contains(&name) => {}
                Some(name) => {
                    diagnostics.push(degraded(
                        media_or_hosted_feature(name),
                        format!("content.part:{name}"),
                    ));
                }
                None => diagnostics.push(ignored("none", "content.part:none")),
            }
        }
    }
}

fn media_diagnostic(name: &str, reason: &str) -> FeatureDiagnostic {
    degraded(media_or_hosted_feature(name), reason)
}

fn media_degraded(name: &str, reason: &str) -> FeatureDiagnostic {
    degraded(media_or_hosted_feature(name), reason)
}

fn media_or_hosted_feature(name: &str) -> String {
    match name {
        "input_file_unsupported" => "media:file_input".to_string(),
        "input_audio_unsupported" => "media:audio_input".to_string(),
        "input_image_file_id" => "media:image_file_id".to_string(),
        "input_image_url_unsupported" => "media:image_url".to_string(),
        name if is_hosted_name(name) => format!("hosted:{name}"),
        other => other.to_string(),
    }
}

fn is_hosted_name(name: &str) -> bool {
    matches!(
        name,
        "web_search"
            | "web_search_call"
            | "computer_call"
            | "computer_call_output"
            | "mcp_call"
            | "mcp_list_tools"
            | "local_shell_call"
            | "local_shell_call_output"
    )
}

fn collect_tool_notes(declared: &DeclaredTools, diagnostics: &mut Vec<FeatureDiagnostic>) {
    for note in &declared.notes {
        let diagnostic = match note {
            ToolNote::Ignored { kind } => ignored(
                if is_hosted_name(kind) {
                    format!("hosted:{kind}")
                } else {
                    kind.clone()
                },
                format!("tools.ignored:{kind}"),
            ),
            ToolNote::Duplicate {
                name,
                kept,
                dropped,
            } => {
                let reason = format!("tools.duplicate:{name} kept={kept} dropped={dropped}");
                ignored(reason.clone(), reason)
            }
        };
        diagnostics.push(diagnostic);
    }
}

fn collect_text_format(request: &Value, diagnostics: &mut Vec<FeatureDiagnostic>) {
    if let Some(reason) = text_format_kind(request).details() {
        diagnostics.push(ignored(reason.clone(), reason));
    }
}

fn hosted_orphan_diagnostic(request: &Value) -> Option<FeatureDiagnostic> {
    let items = request.get("input").and_then(Value::as_array)?;
    let known_calls = items
        .iter()
        .filter_map(|item| {
            let item_type = item.get("type").and_then(Value::as_str)?;
            matches!(
                item_type,
                "web_search_call" | "computer_call" | "mcp_call" | "local_shell_call"
            )
            .then(|| item.get("call_id").and_then(Value::as_str))
            .flatten()
        })
        .collect::<std::collections::HashSet<_>>();
    let has_orphan = items.iter().any(|item| {
        matches!(
            item.get("type").and_then(Value::as_str),
            Some("computer_call_output" | "local_shell_call_output")
        ) && !item
            .get("call_id")
            .and_then(Value::as_str)
            .is_some_and(|call_id| known_calls.contains(call_id))
    });
    has_orphan.then(|| {
        degraded(
            "hosted:orphan_output",
            "hosted tool output has no matching hosted call in history",
        )
    })
}

fn lifecycle_diagnostics(request: &Value) -> Vec<FeatureDiagnostic> {
    let mut diagnostics = Vec::new();
    if request
        .get("background")
        .is_some_and(|value| value.as_bool() == Some(true))
    {
        diagnostics.push(rejected(
            "background",
            "background execution is not available on a Chat upstream",
        ));
    } else if request
        .get("background")
        .is_some_and(|value| !value.is_null())
    {
        diagnostics.push(ignored("background", "request.field:background"));
    }
    if request
        .get("previous_response_id")
        .is_some_and(|value| !value.is_null())
    {
        diagnostics.push(rejected(
            "previous_response_id",
            "Responses history is not stored by the stateless Chat adapter",
        ));
    }
    if request
        .get("max_tool_calls")
        .is_some_and(|value| !value.is_null())
    {
        diagnostics.push(rejected(
            "max_tool_calls",
            "Chat upstream cannot enforce max_tool_calls",
        ));
    }
    diagnostics
}

fn normalize_diagnostics(mut diagnostics: Vec<FeatureDiagnostic>) -> Vec<FeatureDiagnostic> {
    diagnostics.sort_by(|left, right| {
        left.feature
            .cmp(&right.feature)
            .then_with(|| {
                disposition_rank(left.disposition).cmp(&disposition_rank(right.disposition))
            })
            .then_with(|| right.blocking.cmp(&left.blocking))
            .then_with(|| left.reason.cmp(&right.reason))
    });
    diagnostics.dedup_by(|later, earlier| later.feature == earlier.feature);
    diagnostics
}

fn disposition_rank(disposition: FeatureDisposition) -> u8 {
    match disposition {
        FeatureDisposition::Rejected => 0,
        FeatureDisposition::Degraded => 1,
        FeatureDisposition::Ignored => 2,
        FeatureDisposition::Forwarded => 3,
    }
}
