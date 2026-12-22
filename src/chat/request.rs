//! Chat request preparation and upstream protocol normalization.

use crate::CompatError;
use bytes::Bytes;
use serde_json::Value;

/// Rule identifier callers can log when roles are normalized.
pub const ROLE_RULE_ID: &str = "compat/developer-role";

type ChatMutator<'a> = dyn FnMut(&mut Value) -> Result<bool, CompatError> + 'a;

/// Low-level Chat request metadata produced by request preparation.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreparedChatRequest {
    /// Replacement body. `None` means the original request bytes are reused.
    pub(crate) body: Option<Bytes>,
    /// Whether the original client requested SSE.
    downstream_stream: bool,
    /// Model requested by the client.
    requested_model: String,
    /// Whether the original body was a valid JSON object.
    valid_json_object: bool,
}

impl PreparedChatRequest {
    /// Returns true when the original client asked for an SSE response.
    #[must_use]
    pub fn downstream_stream(&self) -> bool {
        self.downstream_stream
    }

    /// Returns the model the client asked for, or an empty string.
    #[must_use]
    pub fn requested_model(&self) -> &str {
        &self.requested_model
    }

    /// Returns true when the client body was a valid JSON object.
    #[must_use]
    pub fn valid_json_object(&self) -> bool {
        self.valid_json_object
    }
}

/// Prepared Chat request. Use the accessors rather than depending on fields.
#[derive(Debug)]
#[non_exhaustive]
pub struct PreparedChat {
    request: PreparedChatRequest,
    value: Option<Value>,
    body_changed: bool,
    role_changes: RoleChanges,
}

impl PreparedChat {
    /// Returns the low-level request metadata.
    #[must_use]
    pub fn request(&self) -> &PreparedChatRequest {
        &self.request
    }

    /// Returns the parsed request, or `None` when the body was not a JSON object.
    #[must_use]
    pub fn value(&self) -> Option<&Value> {
        self.value.as_ref()
    }

    /// Returns true when the upstream body differs from the client bytes.
    #[must_use]
    pub fn body_changed(&self) -> bool {
        self.body_changed
    }

    /// Returns a replacement body when the library changed it.
    #[must_use]
    pub fn rewritten_body(&self) -> Option<Bytes> {
        self.request.body.clone()
    }

    /// Reports developer role conversions performed during preparation.
    #[must_use]
    pub fn role_changes(&self) -> RoleChanges {
        self.role_changes
    }
}

/// Parses a valid Chat JSON object (not an array) without rewriting it.
#[must_use]
pub fn parse_chat_request(bytes: &[u8]) -> Option<Value> {
    serde_json::from_slice::<Value>(bytes)
        .ok()
        .filter(Value::is_object)
}

/// Parses a Chat request and forces `stream:true` for the upstream.
///
/// Valid JSON objects are returned to the caller for caller-side mutations.
/// Byte changes preserve every field except the top-level `stream` value.
///
/// # Panics
///
/// Panics only if the internal preparation step reports an error, which cannot
/// happen because no mutator is supplied.
#[must_use]
pub fn prepare_chat_request(bytes: &[u8]) -> PreparedChat {
    prepare_chat_request_inner(bytes, None)
        .expect("preparing a request without a mutator cannot fail")
}

/// Prepares a Chat request while letting the caller apply prompt policies.
///
/// The callback runs after parsing and after `stream:true` is inserted. The
/// library then normalizes roles and encodes the final value, so the returned
/// JSON and body cannot diverge.
///
/// # Errors
///
/// Returns the callback's [`CompatError`] unchanged when the caller rejects
/// the request.
pub fn prepare_chat_request_with<F>(
    bytes: &[u8],
    mut mutator: F,
) -> Result<PreparedChat, CompatError>
where
    F: FnMut(&mut Value) -> Result<bool, CompatError>,
{
    prepare_chat_request_inner(bytes, Some(&mut mutator))
}

fn prepare_chat_request_inner(
    bytes: &[u8],
    mutator: Option<&mut ChatMutator<'_>>,
) -> Result<PreparedChat, CompatError> {
    let Ok(Value::Object(mut object)) = serde_json::from_slice::<Value>(bytes) else {
        return Ok(PreparedChat {
            request: PreparedChatRequest {
                body: None,
                downstream_stream: false,
                requested_model: String::new(),
                valid_json_object: false,
            },
            value: None,
            body_changed: false,
            role_changes: RoleChanges::default(),
        });
    };
    let downstream_stream = object
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let requested_model = object
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let stream_was_true = object.get("stream") == Some(&Value::Bool(true));
    object.insert("stream".to_string(), Value::Bool(true));
    let mut value = Value::Object(object);
    let caller_changed = mutator.map_or(Ok(false), |mutator| mutator(&mut value))?;
    let role_changes = normalize_roles(&mut value);
    let body_changed = !stream_was_true || role_changes.changed() || caller_changed;
    let body = if body_changed {
        if caller_changed || role_changes.changed() {
            Some(encode_chat(&value))
        } else {
            Some(force_top_level_stream_true(bytes))
        }
    } else {
        None
    };
    Ok(PreparedChat {
        request: PreparedChatRequest {
            body,
            downstream_stream,
            requested_model,
            valid_json_object: true,
        },
        value: Some(value),
        body_changed,
        role_changes,
    })
}

/// Number of message roles normalized for Chat upstream compatibility.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RoleChanges {
    /// Messages changed from `developer` to `system`.
    pub developer_to_system: usize,
}

impl RoleChanges {
    /// Returns true when at least one role was changed.
    #[must_use]
    pub fn changed(self) -> bool {
        self.developer_to_system > 0
    }
}

/// Normalizes message roles accepted by Chat upstreams.
///
/// The upstream only accepts `system` for developer instructions. The match is
/// ASCII case-insensitive; every other role and all message content is left
/// untouched.
pub fn normalize_roles(value: &mut Value) -> RoleChanges {
    let mut changes = RoleChanges::default();
    let Some(messages) = value.get_mut("messages").and_then(Value::as_array_mut) else {
        return changes;
    };
    for message in messages {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        let is_developer = object
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| role.eq_ignore_ascii_case("developer"));
        if is_developer {
            object.insert("role".to_string(), Value::String("system".to_string()));
            changes.developer_to_system += 1;
        }
    }
    changes
}

/// Replaces only the top-level `stream` value, preserving all other bytes.
///
/// Invalid JSON or nested `stream` fields are returned unchanged. This mirrors
/// prefix-preserving behavior used by compatibility gateways.
///
/// # Examples
///
/// ```
/// use openai_compat::chat::force_top_level_stream_true;
///
/// let body = force_top_level_stream_true(br#"{"model":"m","stream":false}"#);
/// assert_eq!(&body[..], br#"{"model":"m","stream":true}"#);
/// ```
// Long but linear byte scanner; splitting it would separate the string-escape
// bookkeeping from the depth tracking that keeps it correct.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn force_top_level_stream_true(bytes: &[u8]) -> Bytes {
    let Some(object_start) = bytes.iter().position(|byte| !byte.is_ascii_whitespace()) else {
        return Bytes::copy_from_slice(bytes);
    };
    if bytes[object_start] != b'{' {
        return Bytes::copy_from_slice(bytes);
    }
    let Some(scan) = top_level_stream_values(bytes, object_start) else {
        return Bytes::copy_from_slice(bytes);
    };
    let ranges = scan.ranges;
    let closing = scan.closing;
    if !ranges.is_empty() {
        if ranges
            .iter()
            .all(|(start, end)| &bytes[*start..*end] == b"true")
        {
            return Bytes::copy_from_slice(bytes);
        }
        let mut replaced = Vec::with_capacity(bytes.len());
        let mut cursor = 0;
        for (start, end) in ranges {
            replaced.extend_from_slice(&bytes[cursor..start]);
            replaced.extend_from_slice(b"true");
            cursor = end;
        }
        replaced.extend_from_slice(&bytes[cursor..]);
        return Bytes::from(replaced);
    }
    if let Some(closing) = closing {
        let previous = bytes[..closing]
            .iter()
            .rfind(|byte| !byte.is_ascii_whitespace())
            .copied();
        let mut inserted = Vec::with_capacity(bytes.len() + 15);
        inserted.extend_from_slice(&bytes[..closing]);
        if !matches!(previous, Some(b'{' | b',')) {
            inserted.push(b',');
        }
        inserted.extend_from_slice(b"\"stream\":true");
        inserted.extend_from_slice(&bytes[closing..]);
        return Bytes::from(inserted);
    }
    Bytes::copy_from_slice(bytes)
}

struct TopLevelStreamValues {
    ranges: Vec<(usize, usize)>,
    closing: Option<usize>,
}

fn top_level_stream_values(bytes: &[u8], object_start: usize) -> Option<TopLevelStreamValues> {
    let mut ranges = Vec::new();
    let mut index = object_start + 1;
    let mut expect_key = true;
    let mut has_member = false;
    while index < bytes.len() {
        index = skip_json_whitespace(bytes, index);
        if index >= bytes.len() {
            return None;
        }
        if expect_key {
            if bytes[index] == b'}' && !has_member {
                return Some(TopLevelStreamValues {
                    ranges,
                    closing: Some(index),
                });
            }
            if bytes[index] != b'"' {
                return None;
            }
            let key_end = scan_json_string_end(bytes, index)?;
            let is_stream = serde_json::from_slice::<String>(&bytes[index..key_end])
                .is_ok_and(|key| key == "stream");
            index = skip_json_whitespace(bytes, key_end);
            if bytes.get(index) != Some(&b':') {
                return None;
            }
            let value_start = skip_json_whitespace(bytes, index + 1);
            let value_end = scan_json_value_end(bytes, value_start)?;
            if is_stream {
                ranges.push((value_start, value_end));
            }
            has_member = true;
            index = value_end;
            expect_key = false;
            continue;
        }
        match bytes[index] {
            b',' => {
                expect_key = true;
                index += 1;
            }
            b'}' => {
                return Some(TopLevelStreamValues {
                    ranges,
                    closing: Some(index),
                });
            }
            _ => return None,
        }
    }
    None
}

fn skip_json_whitespace(bytes: &[u8], mut index: usize) -> usize {
    while index < bytes.len() && bytes[index].is_ascii_whitespace() {
        index += 1;
    }
    index
}

fn scan_json_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut index = start + 1;
    let mut escaped = false;
    while index < bytes.len() {
        let byte = bytes[index];
        if escaped {
            escaped = false;
        } else if byte == b'\\' {
            escaped = true;
        } else if byte == b'"' {
            return Some(index + 1);
        }
        index += 1;
    }
    None
}

fn scan_json_value_end(bytes: &[u8], start: usize) -> Option<usize> {
    let first = *bytes.get(start)?;
    if first == b'"' {
        return scan_json_string_end(bytes, start);
    }
    if first == b'{' || first == b'[' {
        let mut depth = 1usize;
        let mut index = start + 1;
        while index < bytes.len() {
            match bytes[index] {
                b'"' => index = scan_json_string_end(bytes, index)?,
                b'{' | b'[' => {
                    depth += 1;
                    index += 1;
                }
                b'}' | b']' => {
                    depth -= 1;
                    index += 1;
                    if depth == 0 {
                        return Some(index);
                    }
                }
                _ => index += 1,
            }
        }
        return None;
    }
    let mut index = start;
    while index < bytes.len()
        && !bytes[index].is_ascii_whitespace()
        && !matches!(bytes[index], b',' | b'}' | b']')
    {
        index += 1;
    }
    (index > start).then_some(index)
}

/// Re-encodes a value after a caller-side mutation.
///
/// # Panics
///
/// Panics only if `serde_json` cannot serialize a [`Value`], which cannot
/// happen for a value built from the JSON data model.
#[must_use]
pub fn encode_chat(value: &Value) -> Bytes {
    Bytes::from(serde_json::to_vec(value).expect("JSON values serialize"))
}
