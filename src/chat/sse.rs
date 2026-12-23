use super::ChatCompletionAccumulator;
use crate::error::CompatError;

/// Processes one complete SSE line.
///
/// Lines without a `data:` prefix, such as `event:` and blank lines, are
/// ignored.
///
/// # Errors
///
/// Propagates any error from [`ChatCompletionAccumulator::push_data`].
pub fn process_sse_line(
    accumulator: &mut ChatCompletionAccumulator,
    line: &[u8],
) -> Result<(), CompatError> {
    let line = String::from_utf8_lossy(line);
    let Some(payload) = line.trim_end().strip_prefix("data:") else {
        return Ok(());
    };
    accumulator.push_data(payload.trim())
}
