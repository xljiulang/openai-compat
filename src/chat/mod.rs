//! Chat Completions compatibility helpers.
//!
//! This module exposes request preparation and SSE aggregation while leaving
//! HTTP status, timeout and trace handling to the host application.

mod accumulator;
mod request;
mod sse;

pub use accumulator::ChatCompletionAccumulator;
pub use request::{
    encode_chat, force_top_level_stream_true, normalize_roles, parse_chat_request,
    prepare_chat_request, prepare_chat_request_with, PreparedChat, PreparedChatRequest,
    RoleChanges, ROLE_RULE_ID,
};
pub use sse::process_sse_line;

#[cfg(test)]
mod tests;
