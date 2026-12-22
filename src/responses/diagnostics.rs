//! Observability for Responses features the translation layer drops.
//!
//! `responses_to_chat` is a pure function with no logger, so a request can lose
//! items, content parts or whole tool declarations without anything appearing
//! in the log. A caller can inspect [`super::PreparedResponses::ignored`] or call
//! [`ignored_feature_details`] once per request to record that degradation.

use super::request::{is_compaction_turn, is_handled_input_type, text_format_kind};
use super::{collect_declared_tools, DeclaredTools, TranslationOptions, Value};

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
    let mut diagnostics = ignored_feature_details_from_declared(request, options, declared)
        .into_iter()
        .map(|detail| diagnostic_from_detail(&detail))
        .collect::<Vec<_>>();

    for (feature, disposition, reason, blocking) in lifecycle_diagnostics(request) {
        diagnostics.retain(|diagnostic| diagnostic.feature != feature);
        diagnostics.push(FeatureDiagnostic {
            feature,
            disposition,
            reason,
            blocking,
        });
    }
    if let Some(diagnostic) = hosted_orphan_diagnostic(request) {
        diagnostics.push(diagnostic);
    }
    diagnostics.sort_by(|left, right| left.feature.cmp(&right.feature));
    diagnostics.dedup_by(|left, right| {
        left.feature == right.feature
            && left.disposition == right.disposition
            && left.reason == right.reason
            && left.blocking == right.blocking
    });
    diagnostics
}

fn diagnostic_from_detail(detail: &str) -> FeatureDiagnostic {
    let feature = if let Some(name) = detail.strip_prefix("input.item_degraded:") {
        media_or_hosted_feature(name)
    } else if let Some(name) = detail.strip_prefix("content.part_degraded:") {
        media_or_hosted_feature(name)
    } else if let Some(name) = detail.strip_prefix("content.part:") {
        media_or_hosted_feature(name)
    } else if let Some(name) = detail.strip_prefix("tools.ignored:") {
        if is_hosted_name(name) {
            format!("hosted:{name}")
        } else {
            name.to_string()
        }
    } else {
        detail
            .strip_prefix("request.field:")
            .or_else(|| detail.strip_prefix("input.item:"))
            .or_else(|| detail.strip_prefix("tools.ignored:"))
            .unwrap_or(detail)
            .to_string()
    };
    let degraded = detail.contains("_degraded")
        || detail.starts_with("content.part:")
        || detail == "request.field:conversation"
        || detail == "request.field:truncation"
        || detail == "request.field:prompt";
    FeatureDiagnostic {
        feature,
        disposition: if degraded {
            FeatureDisposition::Degraded
        } else {
            FeatureDisposition::Ignored
        },
        reason: detail.to_string(),
        blocking: false,
    }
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
    has_orphan.then(|| FeatureDiagnostic {
        feature: "hosted:orphan_output".to_string(),
        disposition: FeatureDisposition::Degraded,
        reason: "hosted tool output has no matching hosted call in history".to_string(),
        blocking: false,
    })
}

fn lifecycle_diagnostics(request: &Value) -> Vec<(String, FeatureDisposition, String, bool)> {
    let mut diagnostics = Vec::new();
    if request
        .get("background")
        .is_some_and(|value| value.as_bool() == Some(true))
    {
        diagnostics.push((
            "background".to_string(),
            FeatureDisposition::Rejected,
            "background execution is not available on a Chat upstream".to_string(),
            true,
        ));
    } else if request
        .get("background")
        .is_some_and(|value| !value.is_null())
    {
        diagnostics.push((
            "background".to_string(),
            FeatureDisposition::Ignored,
            "background=false has no effect on a Chat upstream".to_string(),
            false,
        ));
    }
    if request
        .get("previous_response_id")
        .is_some_and(|value| !value.is_null())
    {
        diagnostics.push((
            "previous_response_id".to_string(),
            FeatureDisposition::Rejected,
            "Responses history is not stored by the stateless Chat adapter".to_string(),
            true,
        ));
    }
    if request
        .get("max_tool_calls")
        .is_some_and(|value| !value.is_null())
    {
        diagnostics.push((
            "max_tool_calls".to_string(),
            FeatureDisposition::Rejected,
            "Chat upstream cannot enforce max_tool_calls".to_string(),
            true,
        ));
    }
    diagnostics
}

pub(super) fn ignored_feature_details_from_declared(
    request: &Value,
    options: TranslationOptions,
    declared: &DeclaredTools,
) -> Vec<String> {
    let mut details = Vec::new();
    collect_input_items(request, &mut details, options);
    collect_content_parts(request, &mut details, options);
    collect_request_fields(request, &mut details);
    details.extend(declared.notes.iter().cloned());
    details.extend(text_format_kind(request).details());
    if is_compaction_turn(request) && request.get("tools").is_some() {
        details.push("tools.suppressed_by_compaction".to_string());
    }
    details.sort();
    details.dedup();
    details
}

fn collect_request_fields(request: &Value, details: &mut Vec<String>) {
    for field in UNHANDLED_REQUEST_FIELDS {
        if request.get(field).is_some_and(|value| !value.is_null()) {
            details.push(format!("request.field:{field}"));
        }
    }
}

fn collect_input_items(request: &Value, details: &mut Vec<String>, options: TranslationOptions) {
    let Some(items) = request.get("input").and_then(Value::as_array) else {
        return;
    };
    for item in items {
        let Some(object) = item.as_object() else {
            details.push("input.item:non_object".to_string());
            continue;
        };
        match object.get("type").and_then(Value::as_str) {
            Some(name) => {
                if !is_handled_input_type(name) {
                    details.push(format!("input.item:{name}"));
                } else if name == "input_file" && !options.supports_file_input() {
                    details.push("input.item_degraded:input_file_unsupported".to_string());
                } else if name == "input_audio" && !options.supports_audio_input() {
                    details.push("input.item_degraded:input_audio_unsupported".to_string());
                } else if name == "input_image"
                    && object.get("image_url").is_none_or(Value::is_null)
                {
                    if object.get("file_id").and_then(Value::as_str).is_some() {
                        details.push("input.item_degraded:input_image_file_id".to_string());
                    } else {
                        details.push("input.item_degraded:input_image_unavailable".to_string());
                    }
                } else if name == "input_image"
                    && !options.media_capabilities().supports_image_url()
                {
                    details.push("input.item_degraded:input_image_url_unsupported".to_string());
                } else if super::request::DEGRADED_INPUT_TYPES.contains(&name) {
                    details.push(format!("input.item_degraded:{name}"));
                }
            }
            // An item without a type is treated as a message only when it
            // carries a role, matching the fallback in `translate_input_items`.
            None if !object.contains_key("role") => details.push("input.item:none".to_string()),
            None => {}
        }
    }
}

fn collect_content_parts(request: &Value, details: &mut Vec<String>, options: TranslationOptions) {
    let Some(items) = request.get("input").and_then(Value::as_array) else {
        return;
    };
    for item in items {
        let Some(parts) = item.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            if part.get("text").and_then(Value::as_str).is_some() {
                continue;
            }
            match part.get("type").and_then(Value::as_str) {
                Some("input_file") if !options.supports_file_input() => {
                    details.push("content.part:input_file_unsupported".to_string());
                }
                Some("input_audio") if !options.supports_audio_input() => {
                    details.push("content.part:input_audio_unsupported".to_string());
                }
                Some("input_image") if part.get("image_url").is_none_or(Value::is_null) => {
                    if part.get("file_id").and_then(Value::as_str).is_some() {
                        details.push("content.part_degraded:input_image_file_id".to_string());
                    } else {
                        details.push("content.part_degraded:input_image_unavailable".to_string());
                    }
                }
                Some("input_image") if !options.media_capabilities().supports_image_url() => {
                    details.push("content.part:input_image_url_unsupported".to_string());
                }
                Some(name) if HANDLED_CONTENT_PARTS.contains(&name) => {}
                Some(name) => details.push(format!("content.part:{name}")),
                None => details.push("content.part:none".to_string()),
            }
        }
    }
}
