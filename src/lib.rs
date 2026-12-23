//! `OpenAI` Responses and Chat Completions protocol compatibility translation.
//!
//! This crate does one thing: translate between the `OpenAI` Responses API and
//! Chat Completions. It listens on no port, performs no authentication, routing,
//! retries or logging, and assumes no particular caller.
//!
//! The supported direction is a Responses client talking to a Chat Completions
//! upstream. Requests are translated forward with [`responses::prepare_responses`],
//! and upstream Chat responses come back through
//! [`responses::chat_to_responses`] or [`responses::ResponsesStream`].
//! The opposite direction (a Chat client behind a Responses upstream) is
//! explicitly outside this crate's supported scope.
//!
//! Start with [`chat::prepare_chat_request`] for Chat compatibility,
//! [`responses::prepare_responses`] for Responses translation, and
//! [`chat::ChatCompletionAccumulator`] for non-streaming Chat aggregation.
//!
//! Public structs that may evolve are non-exhaustive; use accessors where
//! available.
//!
//! # Chat request preparation
//!
//! ```
//! use openai_compat::chat::prepare_chat_request;
//!
//! let input = br#"{"model":"model","stream":false,"messages":[{"role":"developer","content":"rules"}]}"#;
//! let prepared = prepare_chat_request(input);
//!
//! let upstream = prepared.rewritten_body().expect("body was rewritten");
//! assert!(!prepared.request().downstream_stream());
//! assert_eq!(prepared.role_changes().developer_to_system, 1);
//! # let _ = upstream;
//! ```
//!
//! When a caller needs to add prompt material, [`chat::prepare_chat_request_with`]
//! mutates the parsed request before roles are normalized, so the JSON view and
//! the upstream bytes cannot diverge.
//!
//! # Chat stream aggregation
//!
//! Clients that asked for a non-streaming response are served by folding the
//! upstream SSE lines into a standard `chat.completion` object:
//!
//! ```
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! use openai_compat::chat::{process_sse_line, ChatCompletionAccumulator};
//!
//! let mut acc = ChatCompletionAccumulator::default();
//! process_sse_line(&mut acc, br#"data: {"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":"stop"}]}"#)?;
//! process_sse_line(&mut acc, b"data: [DONE]")?;
//! let completion = acc.finish("model")?;
//! # let _ = completion;
//! # Ok(())
//! # }
//! # run().unwrap();
//! ```
//!
//! # Responses translation
//!
//! ```
//! # fn run() -> Result<(), Box<dyn std::error::Error>> {
//! use openai_compat::responses::{prepare_responses, TranslationOptions};
//!
//! let request: serde_json::Value =
//!     serde_json::from_str(r#"{"model":"model","input":"hi"}"#)?;
//! let prepared = prepare_responses(&request, true, TranslationOptions::default())?;
//!
//! let chat_request = prepared.chat();     // sent to the Chat upstream
//! let shape = prepared.shape().clone();   // reverse tool map for the response
//! let ignored = prepared.ignored();       // accepted but not carried upstream
//! let unsupported = prepared.unsupported();
//! # let _ = (chat_request, shape, ignored, unsupported);
//! # Ok(())
//! # }
//! # run().unwrap();
//! ```
//!
//! The same [`responses::ToolShape`] must be reused when translating the
//! upstream response, otherwise namespaced and free-form tool calls cannot be
//! restored.
//!
//! For one source of truth across streaming and non-streaming rendering, use
//! [`responses::ChatEventNormalizer`] and [`responses::TranslationEvent`].
//! Their event sequence preserves tool argument bytes, reasoning deltas and
//! the single terminal response state.
//!
//! # Usage accounting
//!
//! By default, a streaming Responses request declares `stream_options.include_usage`
//! for the upstream, because usage is part of the Responses payload the client
//! expects and Chat only reports it on request. A caller-supplied value is kept
//! as-is; only a missing or null `include_usage` is filled in. Upstream usage is
//! mapped when present; when the upstream still omits it, Responses reports
//! zeroes rather than dropping the field. [`responses::TranslationOptions`] can
//! disable this injection when the caller manages `stream_options` itself.

#![deny(missing_docs)]

pub mod chat;
pub mod responses;

pub mod error;
pub mod reasoning;
pub mod roles;

pub(crate) fn has_legacy_function_call(value: &serde_json::Value) -> bool {
    value.is_object()
        && ["name", "arguments", "id"].iter().any(|key| {
            value
                .get(*key)
                .and_then(serde_json::Value::as_str)
                .is_some_and(|field| !field.is_empty())
        })
}

pub(crate) fn unique_identifier(
    base: &str,
    used: &mut std::collections::HashSet<String>,
) -> String {
    if !used.contains(base) {
        used.insert(base.to_string());
        return base.to_string();
    }
    let mut suffix = 2usize;
    loop {
        let candidate = format!("{base}_{suffix}");
        if !used.contains(&candidate) {
            used.insert(candidate.clone());
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

/// Default byte limit for aggregated Chat responses and translated Responses.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
