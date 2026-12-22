use super::{json, Value, COMPACTION_ITEM_TYPES, COMPACTION_PLACEHOLDER, COMPACTION_PROMPT};

/// Replaces compaction items with plain messages.
///
/// Returns `None` when the history holds no compaction item, so the common case
/// does not clone the input array.
pub(super) fn rewrite_compaction_items(items: &[Value]) -> Option<Vec<Value>> {
    let needs_rewrite = items.iter().any(|item| {
        matches!(
            item.get("type").and_then(Value::as_str),
            Some("compaction_trigger")
        ) || COMPACTION_ITEM_TYPES.contains(&item.get("type").and_then(Value::as_str).unwrap_or(""))
    });
    if !needs_rewrite {
        return None;
    }
    Some(
        items
            .iter()
            .map(|item| match item.get("type").and_then(Value::as_str) {
                Some("compaction_trigger") => user_text_message(COMPACTION_PROMPT),
                Some(name) if COMPACTION_ITEM_TYPES.contains(&name) => {
                    let text = compaction_summary_text(item)
                        .unwrap_or_else(|| COMPACTION_PLACEHOLDER.to_string());
                    user_text_message(&text)
                }
                _ => item.clone(),
            })
            .collect(),
    )
}

/// Reads the summary body out of a compaction item when the client kept it in
/// plain text. Encrypted checkpoints are unreadable by design.
fn compaction_summary_text(item: &Value) -> Option<String> {
    for key in ["summary", "text"] {
        if let Some(text) = item
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
        {
            return Some(text.to_string());
        }
    }
    let parts = item.get("content")?.as_array()?;
    let text = parts
        .iter()
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n");
    (!text.is_empty()).then_some(text)
}

fn user_text_message(text: &str) -> Value {
    json!({
        "type": "message",
        "role": "user",
        "content": [{ "type": "input_text", "text": text }]
    })
}
