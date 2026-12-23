use crate::error::CompatError;
use serde_json::Value;

/// Kind of tool call represented by a translation event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallKind {
    /// A normal JSON-object function call.
    Function,
    /// A free-form custom tool call.
    Custom,
    /// The synthetic tool-search function.
    ToolSearch,
}

/// Semantic event with Responses-compatible snapshots emitted while
/// translating a Chat response.
///
/// The events preserve output ordering and raw text/argument deltas. Callers
/// may render them as Responses SSE, collect them into a complete Responses
/// object, or inspect them for diagnostics.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TranslationEvent {
    /// Starts the translated response.
    ResponseStarted {
        /// Responses-shaped response metadata.
        response: Value,
    },
    /// Starts a reasoning output item.
    ReasoningStarted {
        /// Responses output index.
        output_index: usize,
        /// Responses item id.
        item_id: String,
        /// Initial item snapshot.
        item: Value,
    },
    /// Starts a reasoning summary content part.
    ReasoningPartStarted {
        /// Responses item id.
        item_id: String,
        /// Responses output index.
        output_index: usize,
        /// Summary part index.
        summary_index: usize,
        /// Initial content part snapshot.
        part: Value,
    },
    /// Adds a reasoning text delta.
    ReasoningDelta {
        /// Responses item id.
        item_id: String,
        /// Responses output index.
        output_index: usize,
        /// Raw reasoning text delta.
        delta: String,
    },
    /// Completes a reasoning output item.
    ReasoningCompleted {
        /// Responses output index.
        output_index: usize,
        /// Final item snapshot.
        item: Value,
    },
    /// Starts an assistant message output item.
    MessageStarted {
        /// Responses output index.
        output_index: usize,
        /// Responses item id.
        item_id: String,
        /// Initial item snapshot.
        item: Value,
    },
    /// Starts a message content part.
    MessageContentStarted {
        /// Responses item id.
        item_id: String,
        /// Responses output index.
        output_index: usize,
        /// Content part index.
        content_index: usize,
        /// Initial content part snapshot.
        part: Value,
    },
    /// Adds visible assistant text.
    TextDelta {
        /// Responses item id.
        item_id: String,
        /// Responses output index.
        output_index: usize,
        /// Content part index.
        content_index: usize,
        /// Raw visible text delta.
        delta: String,
    },
    /// Adds assistant refusal text.
    RefusalDelta {
        /// Responses item id.
        item_id: String,
        /// Responses output index.
        output_index: usize,
        /// Raw refusal delta.
        delta: String,
    },
    /// Completes an assistant message output item.
    MessageCompleted {
        /// Responses output index.
        output_index: usize,
        /// Final item snapshot.
        item: Value,
    },
    /// Starts a tool call output item.
    ToolCallStarted {
        /// Responses output index.
        output_index: usize,
        /// Responses item id.
        item_id: String,
        /// Upstream Chat tool name before namespace restoration.
        raw_name: String,
        /// Restored Responses tool name.
        name: String,
        /// Restored namespace, when present.
        namespace: Option<String>,
        /// Tool call kind.
        kind: ToolCallKind,
        /// Upstream call id.
        call_id: String,
        /// Optional upstream extra content.
        extra_content: Option<Value>,
        /// Initial item snapshot.
        item: Value,
    },
    /// Adds raw tool arguments.
    ToolCallArgumentsDelta {
        /// Tool call kind.
        kind: ToolCallKind,
        /// Responses item id.
        item_id: String,
        /// Responses output index.
        output_index: usize,
        /// Raw argument delta.
        delta: String,
    },
    /// Completes a tool call output item.
    ToolCallCompleted {
        /// Responses output index.
        output_index: usize,
        /// Final item snapshot.
        item: Value,
    },
    /// Carries normalized usage counters.
    Usage {
        /// Responses-shaped usage object.
        usage: Value,
    },
    /// Completes or marks incomplete a response.
    ResponseCompleted {
        /// Final Responses-shaped response object.
        response: Value,
    },
    /// Marks a response incomplete while preserving usable output.
    ResponseIncomplete {
        /// Final Responses-shaped response object.
        response: Value,
        /// Machine-readable incomplete reason.
        reason: String,
    },
    /// Fails a response.
    ResponseFailed {
        /// Final Responses-shaped failed response object.
        response: Value,
        /// Structured compatibility error.
        error: CompatError,
    },
}
