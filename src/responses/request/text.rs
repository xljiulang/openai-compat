use super::{json, Value, DEFAULT_SCHEMA_NAME, MAX_SCHEMA_NAME_BYTES};

/// Classifies the Responses `text.format` field.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::responses) enum TextFormatKind {
    /// No structured output requested.
    Absent,
    /// Plain text, the default; nothing is sent upstream.
    Text,
    JsonObject,
    JsonSchema {
        name: String,
        schema: Value,
        strict: Option<bool>,
    },
    /// A format this translation cannot carry; `details()` explains why.
    Unknown(String),
}

impl TextFormatKind {
    pub(in crate::responses) fn details(&self) -> Option<String> {
        match self {
            Self::Unknown(reason) => Some(format!("text.format.type:{reason}")),
            _ => None,
        }
    }
}

/// Reads `text.format`, accepting both the flat Responses shape and the nested
/// Chat shape, because the client's exact serialization is not observable here.
pub(in crate::responses) fn text_format_kind(request: &Value) -> TextFormatKind {
    let Some(format) = request
        .pointer("/text/format")
        .filter(|value| value.is_object())
    else {
        return TextFormatKind::Absent;
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => TextFormatKind::Text,
        Some("json_object") => TextFormatKind::JsonObject,
        Some("json_schema") => {
            let nested = format.get("json_schema");
            let Some(schema) = format
                .get("schema")
                .filter(|value| value.is_object())
                .or_else(|| {
                    nested
                        .and_then(|nested| nested.get("schema"))
                        .filter(|value| value.is_object())
                })
            else {
                return TextFormatKind::Unknown("json_schema_without_schema".to_string());
            };
            let name = format
                .get("name")
                .and_then(Value::as_str)
                .or_else(|| {
                    nested
                        .and_then(|nested| nested.get("name"))
                        .and_then(Value::as_str)
                })
                .map(sanitize_schema_name)
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| DEFAULT_SCHEMA_NAME.to_string());
            let strict = format.get("strict").and_then(Value::as_bool).or_else(|| {
                nested
                    .and_then(|nested| nested.get("strict"))
                    .and_then(Value::as_bool)
            });
            TextFormatKind::JsonSchema {
                name,
                schema: schema.clone(),
                strict,
            }
        }
        Some(other) => TextFormatKind::Unknown(other.to_string()),
        None => TextFormatKind::Unknown("missing_type".to_string()),
    }
}

pub(super) fn translate_text_format(request: &Value) -> Option<Value> {
    match text_format_kind(request) {
        TextFormatKind::JsonObject => Some(json!({ "type": "json_object" })),
        TextFormatKind::JsonSchema {
            name,
            schema,
            strict,
        } => {
            // The schema is forwarded verbatim: a response schema may have any
            // root type, so the tool-parameter normalization must not run here.
            let mut json_schema = json!({ "name": name, "schema": schema });
            if let Some(strict) = strict {
                json_schema["strict"] = json!(strict);
            }
            Some(json!({ "type": "json_schema", "json_schema": json_schema }))
        }
        TextFormatKind::Absent | TextFormatKind::Text | TextFormatKind::Unknown(_) => None,
    }
}

fn sanitize_schema_name(name: &str) -> String {
    let mut sanitized = String::new();
    for ch in name.trim().chars() {
        if sanitized.len() + ch.len_utf8() > MAX_SCHEMA_NAME_BYTES {
            break;
        }
        sanitized.push(if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            ch
        } else {
            '_'
        });
    }
    sanitized
}
