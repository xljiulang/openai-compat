//! Message-role normalization shared by Chat and Responses translation.

use serde_json::Value;

/// Rule identifier callers can log when roles are normalized.
pub const ROLE_RULE_ID: &str = "compat/developer-role";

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
