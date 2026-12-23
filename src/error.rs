//! Compatibility errors and normalization of upstream Chat error payloads.

use serde_json::Value;

/// Machine-readable category for a compatibility failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorKind {
    /// The caller supplied a request this crate cannot translate.
    InvalidInput,
    /// The upstream answered with an error or a malformed payload.
    Upstream,
    /// The upstream stream ended before it was complete.
    IncompleteStream,
    /// A payload or stream exceeded its configured byte limit.
    LimitExceeded,
    /// A caller-supplied name collides with a name this crate reserves.
    NameConflict,
}

/// Unified error produced by the compatibility crate.
///
/// The fields mirror the `OpenAI` error body so a caller can forward them to the
/// client with minimal reshaping.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompatError {
    kind: ErrorKind,
    code: String,
    error_type: String,
    message: String,
    param: Option<String>,
    retryable: bool,
}

impl CompatError {
    /// Builds an error from its category and OpenAI-shaped fields.
    pub fn new(
        kind: ErrorKind,
        code: impl Into<String>,
        error_type: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            kind,
            code: code.into(),
            error_type: error_type.into(),
            message: message.into(),
            param: None,
            retryable: false,
        }
    }

    /// Records the request parameter the failure points at.
    #[must_use]
    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    /// Marks whether retrying the same request may succeed.
    #[must_use]
    pub fn with_retryable(mut self, retryable: bool) -> Self {
        self.retryable = retryable;
        self
    }

    /// Returns the failure category.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns the machine-readable error code.
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    /// Returns the OpenAI-style error type.
    #[must_use]
    pub fn error_type(&self) -> &str {
        &self.error_type
    }

    /// Returns the human-readable message.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns the request parameter this failure points at, when known.
    #[must_use]
    pub fn param(&self) -> Option<&str> {
        self.param.as_deref()
    }

    /// Reports whether retrying the same request may succeed.
    #[must_use]
    pub fn retryable(&self) -> bool {
        self.retryable
    }
}

impl std::fmt::Display for CompatError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for CompatError {}

/// Upstream Chat error fields normalized into the Responses error shape.
///
/// The payload dialects differ between providers: some nest the fields under
/// `error`, some send `detail` or `base_resp`, and some return a bare string.
/// This type is the single decoded shape the crate maps from.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChatErrorInfo {
    /// Human-readable error message.
    pub message: String,
    /// OpenAI-style error type, or `upstream_error` when the upstream omits it.
    pub error_type: String,
    /// Machine-readable error code, when the upstream reports one.
    pub code: Option<String>,
    /// Request parameter the error points at, when reported.
    pub param: Option<String>,
}

/// Normalizes an upstream Chat error payload.
///
/// `None` produces a placeholder describing an empty error response, so callers
/// never have to synthesize a message themselves.
#[must_use]
pub fn normalize_chat_error(value: Option<&Value>) -> ChatErrorInfo {
    let Some(value) = value else {
        return ChatErrorInfo {
            message: "Upstream returned an empty error response".to_string(),
            error_type: "upstream_error".to_string(),
            code: None,
            param: None,
        };
    };
    let source = value.get("error").unwrap_or(value);
    let message = ["message", "detail", "status_msg"]
        .iter()
        .find_map(|key| source.get(*key).and_then(Value::as_str))
        .map(str::to_string)
        .or_else(|| {
            source
                .pointer("/base_resp/status_msg")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| source.as_str().map(str::to_string))
        .unwrap_or_else(|| {
            serde_json::to_string(source).unwrap_or_else(|_| "Upstream error".to_string())
        });
    let error_type = source
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("upstream_error")
        .to_string();
    let mut code = source
        .get("code")
        .or_else(|| source.pointer("/base_resp/status_code"))
        .map(value_to_code);
    if message
        .to_ascii_lowercase()
        .contains("input token count exceeds the maximum number of tokens allowed")
        || message.to_ascii_lowercase().contains("context length")
    {
        code = Some("context_length_exceeded".to_string());
    }
    let param = source
        .get("param")
        .and_then(Value::as_str)
        .filter(|param| !param.is_empty())
        .map(str::to_string);
    ChatErrorInfo {
        message,
        error_type,
        code,
        param,
    }
}

/// Normalizes an upstream Chat error from raw response text.
///
/// Text that is not JSON is kept verbatim as the message.
#[must_use]
pub fn normalize_chat_error_text(text: &str) -> ChatErrorInfo {
    serde_json::from_str::<Value>(text).ok().map_or_else(
        || ChatErrorInfo {
            message: if text.is_empty() {
                "Upstream returned an empty error response".to_string()
            } else {
                text.to_string()
            },
            error_type: "upstream_error".to_string(),
            code: None,
            param: None,
        },
        |value| normalize_chat_error(Some(&value)),
    )
}

fn value_to_code(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}
