# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.2] - 2026-12-23

### Fixed

- Restored lenient stream handling so non-standard upstreams can continue
  sending content, reasoning and tool deltas after the first `finish_reason`.
  The first finish reason remains unchanged, while `[DONE]`, errors and the
  final `finish()` call remain the terminal boundaries.

## [0.5.1] - 2026-12-23

### Fixed

- `ResponsesStream` now charges inline-think buffering against its byte limit
  immediately, closing a memory-bound bypass through held whitespace and
  reasoning separators.
- Final Responses output items are ordered by their assigned `output_index`
  even when messages, reasoning and tool calls complete in a different order.
- Disabled image capabilities now also apply to images in tool output, including
  embedded data URLs, and produce a structured degradation diagnostic.
- Assistant-history refusal content is preserved instead of being dropped.
- Synthetic tool-call IDs for Chat aggregation, Responses streaming and request
  history no longer collide with explicit IDs; Chat aggregation no longer emits
  empty IDs.
- `ChatCompletionAccumulator` ignores every payload after `[DONE]`.
- Invalid or incompatible `openai_compat_reasoning_state` fields are removed
  before a Chat request is forwarded upstream.
- Usage totals saturate rather than overflowing, and
  `force_top_level_stream_true` leaves invalid JSON unchanged.
- Chat and Responses stream translation stop accepting output deltas for a
  choice after its first non-empty `finish_reason`, while still accepting
  usage, metadata and terminal errors.
- Unknown Responses content parts that happen to carry a `text` field are
  diagnosed instead of being silently dropped.

## [0.5.0] - 2026-12-23

### Changed

- **Breaking:** Shared Chat/Responses helpers now live in the crate-root
  modules `error`, `reasoning` and `roles`:
  `chat::normalize_roles`, `chat::RoleChanges` and `chat::ROLE_RULE_ID` moved
  to `roles::*`; `responses::ChatErrorInfo`, `responses::normalize_chat_error*`
  moved to `error::*`; and `responses::reasoning_text` moved to `reasoning::*`.
- **Breaking:** `CompatError` and `ErrorKind` moved from the crate root to
  `error::*`. The compatibility re-exports from `chat::*` and `responses::*`
  were removed.

### Removed

- **Breaking:** The legacy `ChatError` type alias was removed; use
  `error::CompatError`.

### Added

- Reasoning output items now carry an opaque `openai_compat_reasoning_state`
  extension so private provider reasoning state can survive a Chat →
  Responses → Chat round trip.
- Internal reasoning-state recognition includes common `reasoning_details`,
  signature, encrypted-content and provider-extension fields. No public
  provider/adapter configuration is required.

### Fixed

- Reasoning state is preserved consistently by streaming translation, the
  response collector, `chat_to_responses` and `ChatCompletionAccumulator`.
- Invalid or incompatible reasoning-state extensions fall back to visible
  reasoning text instead of being sent upstream.
- Private reasoning state is included in the stream byte budget and is not
  rendered as visible reasoning content.

## [0.4.2] - 2026-12-22

### Fixed

- The first non-empty Chat `finish_reason` is retained when later completion
  chunks repeat or replace it.
- Continuous text and refusal output now share one assistant message item with
  ordered content parts in the event normalizer, collector and SSE renderer.

### Changed

- The Responses state machine emits typed `TranslationEvent` values directly,
  removing event-name/JSON compatibility adapters and duplicate terminal SSE
  construction.
- Responses diagnostics are generated once as structured decisions, then
  sorted, deduplicated and projected to the compatibility detail helpers.

### Internal

- Split Chat request preparation, SSE accumulation and SSE line processing into
  private modules.
- Split Responses state, request conversion and tests by responsibility while
  preserving the public API and all existing test cases.

## [0.4.1] - 2026-12-22

### Fixed

- Tool-start events now retain the upstream Chat tool name separately from the
  restored Responses name and namespace.
- Tool-search argument deltas keep their `ToolSearch` kind and no longer render
  as ordinary function-call SSE events.
- `responses_to_chat` now applies the same blocking lifecycle-feature
  validation as `prepare_responses`.
- Removed the obsolete duplicate non-streaming translation implementation and
  restored the strict pedantic clippy gate.

## [0.4.0] - 2026-12-22

### Added

- Added structured `FeatureDiagnostic` / `FeatureDisposition` reporting for
  Responses lifecycle fields.
- Added `MediaCapabilities` for structured image URL, file and audio input
  capability declarations; unresolved `file_id` media now degrades explicitly.
- Added the public `TranslationEvent` API and `ChatEventNormalizer` for
  fine-grained, semantic Chat-to-Responses translation events with
  Responses-compatible snapshots.
- Added `ResponsesResponseCollector` and `chat_to_events` so callers can
  collect the same event stream into a complete Responses object.

### Changed

- `PreparedResponses::diagnostics()` now distinguishes ignored, degraded and
  rejected lifecycle features while retaining the existing `ignored()` and
  `unsupported()` accessors.
- `background=true`, `previous_response_id` and non-null `max_tool_calls` now
  return `unsupported_feature` with the field name in `param`.
- Hosted tool items are preserved as typed canonical-JSON context blocks
  instead of being converted into executable Chat tool calls.
- `chat_to_responses` now routes through the event normalization and collection
  layer while preserving its existing output and error contract.
- Streaming and non-streaming translation share the same semantic event
  vocabulary for text, reasoning, refusal, tool calls, usage and terminal
  states.

## [0.3.0] - 2026-12-17

### Added

- `TranslationOptions::with_inject_stream_options` / `inject_stream_options`
  controls whether streaming requests synthesize `stream_options.include_usage`.
  The default keeps the existing behavior; disabling it preserves an explicit
  downstream `stream_options` object unchanged.
- `TranslationOptions::with_normalize_system_messages` /
  `normalize_system_messages` can disable system-message consolidation and
  relocation while retaining the required `developer -> system` normalization.
- Known untranslated top-level Responses fields are reported in ignored
  diagnostics as `request.field:<name>`: `include`, `store`, `truncation`,
  `background`, `conversation`, `safety_identifier`, `max_tool_calls` and
  `prompt`. Null values are not reported, and `previous_response_id` remains
  only in `unsupported`.

### Performance

- Cleaner handling borrows unchanged text when no `ResponseCleaner` is
  configured, avoiding a temporary string allocation for every text chunk.

## [0.2.4] - 2026-12-15

### Fixed

- Empty legacy `function_call` placeholders are ignored by streaming and
  non-streaming Responses translation and Chat SSE aggregation. Placeholders
  containing a call name, arguments or id remain validated normally.

## [0.2.3] - 2026-12-15

### Fixed

- Responses streaming now keeps a tool call in the existing track when its
  function name arrives before a later non-empty call id without an index.
  Different named calls without an index still remain separate.

## [0.2.2] - 2026-12-15

### Fixed

- Leading whitespace-only text no longer opens a blank streaming assistant
  message before visible output begins. Once visible text has started, interior
  and trailing whitespace chunks remain preserved and emitted incrementally.

## [0.2.1] - 2026-12-15

### Fixed

- Streaming Responses text now preserves non-empty whitespace-only chunks, and
  `ResponseCleaner` runs after inline reasoning extraction consistently with
  non-streaming translation.
- Chat request preparation now distinguishes JSON values from keys when forcing
  `stream:true`, including string values equal to `stream`, escaped keys and
  existing non-boolean values.
- Chat refusal aggregation writes `message.refusal`; Responses streaming now
  forwards `response.refusal.delta` / `response.refusal.done` events.
- Legacy `function_call` streaming now completes with `finish_reason =
  function_call` instead of reporting an incomplete stream; missing names and
  invalid arguments are validated consistently.
- Upstream error chunks terminate the Responses stream immediately and block
  later chunks.
- `n > 1` is rejected with `InvalidInput` (`param = "n"`), and upstream
  multi-choice responses fail with `multiple_choices_unsupported` instead of
  silently dropping or merging choices.
- `ResponsesStream::with_max_bytes` now accounts for pending reasoning, call
  metadata, `extra_content` and refusal text in addition to text and arguments.
- Multimodal system/developer messages are preserved during system-message
  consolidation. `input_image` accepts string and object `image_url` forms;
  `file_id` image inputs use a text placeholder and are reported in diagnostics.
- Non-streaming tool calls validate missing function names and synthesize missing
  `call_id` values; streaming and non-streaming `tool_search` bare-string
  arguments now produce the same query object.
- `normalize_chat_error` skips `null` message fields and falls back to later
  string fields before serializing the whole error object.

### Performance

- Tool-output media detection avoids cloning outputs that contain no media, and
  Responses streaming avoids cloning completed output items before storing them.

## [0.2.0] - 2026-11-20

### Added

- `stream_options.include_usage` is now declared for every streaming Responses
  request, so upstream Chat usage can be mapped back. A caller-supplied
  `stream_options` object is preserved as-is; only a missing or `null`
  `include_usage` is filled in. Non-streaming requests do not carry the field.
- `ResponsesStream::with_max_bytes` caps how much translated output the stream
  retains, defaulting to `DEFAULT_MAX_RESPONSE_BYTES` (64 MiB). A breached limit
  fails the response with `response_too_large` instead of truncating silently.
- `PreparedResponses::chat` and `PreparedResponses::into_chat` expose the
  translated Chat body.
- `CHANGELOG.md` and a CI workflow covering formatting, lints, tests and docs.

### Changed

- **Breaking:** `ResponseCleaner` is now
  `Arc<dyn Fn(&str) -> String + Send + Sync>` instead of a bare function
  pointer, so a cleaner can capture per-request configuration.
- **Breaking:** `PreparedResponses` fields are private. Use `chat()`,
  `shape()`, `ignored()` and `unsupported()` instead of direct field access.
- **Breaking:** a malformed upstream SSE payload is reported as
  `ErrorKind::Upstream` rather than `ErrorKind::InvalidInput`; the caller's own
  invalid request body still reports `InvalidInput`.
- Chat-side error messages are English only, matching the Responses module and
  OpenAI error bodies.
- Placeholder text injected into translated conversations now names
  `openai-compat` instead of "the proxy".
- `rust-version` is declared as 1.82, and the unused `serde` derive feature was
  dropped.

### Fixed

- Streaming Responses translation no longer accumulates output without bound.
- Several internal `#[must_use]`, documentation and clone-efficiency lints were
  cleared; `clippy::pedantic` now passes with warnings denied.
- Empty-result assertions in the test suite now use `assert_eq!`, which reports
  the actual value on failure and satisfies the newer `assert_is_empty` lint.

### CI

- The lint toolchain is pinned via `CI_TOOLCHAIN` instead of tracking floating
  `stable`, so a newly released clippy lint cannot fail the build on its own.

## [0.1.0] - 2026-11-20

### Added

- Initial extraction of the protocol compatibility kernel: Chat request
  preparation, Chat SSE aggregation, Responses to Chat translation and Chat to
  Responses translation (JSON and SSE), including namespaced and free-form
  tools, media relocation, reasoning extraction, compaction handling and usage
  mapping.

[Unreleased]: https://github.com/xljiulang/openai-compat/compare/v0.4.3...HEAD
[0.4.3]: https://github.com/xljiulang/openai-compat/releases/tag/v0.4.3
[0.4.1]: https://github.com/xljiulang/openai-compat/releases/tag/v0.4.1
[0.4.0]: https://github.com/xljiulang/openai-compat/releases/tag/v0.4.0
[0.3.0]: https://github.com/xljiulang/openai-compat/releases/tag/v0.3.0
[0.2.4]: https://github.com/xljiulang/openai-compat/releases/tag/v0.2.4
[0.2.3]: https://github.com/xljiulang/openai-compat/releases/tag/v0.2.3
[0.2.2]: https://github.com/xljiulang/openai-compat/compare/v0.2.0...v0.2.2
[0.2.1]: https://github.com/xljiulang/openai-compat/releases/tag/v0.2.1
[0.2.0]: https://github.com/xljiulang/openai-compat/releases/tag/v0.2.0
[0.1.0]: https://github.com/xljiulang/openai-compat/commits/main
