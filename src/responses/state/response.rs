use super::super::{json, normalize_arguments, usage_to_responses, TranslationEvent};
use super::StateMachine;

impl StateMachine {
    /// Validates accumulated output and appends the single terminal response.
    pub(super) fn finish_response(&mut self, events: &mut Vec<TranslationEvent>) {
        let incomplete_reason = self.validate_terminal_output();
        if self.failure.is_none() {
            let calls = std::mem::take(&mut self.calls);
            events.extend(self.finish_calls(calls.into_values()));
        }
        let output = std::mem::take(&mut self.output)
            .into_values()
            .collect::<Vec<_>>();
        let usage = usage_to_responses(self.usage.as_ref());
        let (terminal, emit_usage) = if let Some(failure) = self.failure.take() {
            let response = json!({
                "id": self.response_id,
                "object": "response",
                "created_at": self.created_at,
                "status": "failed",
                "model": self.model,
                "service_tier": self.service_tier,
                "system_fingerprint": self.system_fingerprint,
                "output": output,
                "error": null
            });
            (
                TranslationEvent::ResponseFailed {
                    response,
                    error: failure,
                },
                false,
            )
        } else if let Some(reason) = incomplete_reason {
            let reason = reason.to_string();
            (
                TranslationEvent::ResponseIncomplete {
                    response: json!({
                        "id": self.response_id,
                        "object": "response",
                        "created_at": self.created_at,
                        "status": "incomplete",
                        "model": self.model,
                        "service_tier": self.service_tier,
                        "system_fingerprint": self.system_fingerprint,
                        "output": output,
                        "error": null,
                        "incomplete_details": { "reason": reason.clone() },
                        "usage": usage
                    }),
                    reason,
                },
                true,
            )
        } else {
            (
                TranslationEvent::ResponseCompleted {
                    response: json!({
                        "id": self.response_id,
                        "object": "response",
                        "created_at": self.created_at,
                        "status": "completed",
                        "model": self.model,
                        "service_tier": self.service_tier,
                        "system_fingerprint": self.system_fingerprint,
                        "output": output,
                        "error": null,
                        "usage": usage
                    }),
                },
                true,
            )
        };
        if emit_usage && !usage.is_null() {
            events.push(TranslationEvent::Usage {
                usage: usage.clone(),
            });
        }
        events.push(terminal);
    }

    fn validate_terminal_output(&mut self) -> Option<&'static str> {
        let missing_finish = self.finish_reason.is_none();
        if self.failure.is_none()
            && missing_finish
            && self.output.is_empty()
            && self.calls.is_empty()
        {
            self.failure = Some(super::upstream_error(
                "incomplete_stream",
                "upstream stream ended without output or finish_reason",
            ));
        }
        let incomplete_reason = match self.finish_reason.as_deref() {
            Some("length") => Some("max_output_tokens"),
            Some("content_filter" | "sensitive") => Some("content_filter"),
            None if self.failure.is_none() => Some("max_output_tokens"),
            _ => None,
        };
        if self.failure.is_none() && incomplete_reason.is_none() {
            for call in self.calls.values() {
                if call.display_name.is_empty() {
                    self.failure = Some(super::upstream_error(
                        "upstream_tool_call_dropped",
                        "upstream returned a tool call without a function name",
                    ));
                    break;
                }
                if !call.custom && !call.tool_search && normalize_arguments(&call.arguments).1 {
                    self.failure = Some(super::upstream_error(
                        "malformed_tool_call_arguments",
                        format!("tool call arguments for {} are invalid", call.display_name),
                    ));
                    break;
                }
            }
        }
        incomplete_reason
    }
}
