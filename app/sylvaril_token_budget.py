"""Completion-token budgets that fit the loaded context.

Part of the lmstudio_settings split (#4403).
"""


class TokenBudgetError(ValueError):
    """The prompt and safety reserve do not fit the verified context."""


def get_effective_max_tokens(fallback, context_length=None, messages=None,
                             hard_max=None, reserve=512, scale_to_context=True,
                             max_input_tokens=None):
    """Return a context-safe completion budget for a production LLM call.

    ``fallback`` is the conservative allowance used when live model context is
    unknown.  A verified larger context may raise it, but never beyond the
    call-specific ``hard_max`` or the space left after prompt and reserve.
    Character-based prompt estimation is deliberately conservative because
    this helper must work without loading a model-specific tokenizer.
    """
    fallback = max(1, int(fallback))
    hard_max = max(1, int(hard_max or fallback))
    fallback = min(fallback, hard_max)
    from llm_request_budget import get_prompt_token_estimate
    prompt_tokens = get_prompt_token_estimate(messages)
    if max_input_tokens is not None and prompt_tokens > max_input_tokens:
        raise TokenBudgetError(
            f"Prompt estimate ({prompt_tokens}) exceeds the input ceiling "
            f"({max_input_tokens}). Reduce the input or adjust the profile input limit.")
    if not context_length:
        return min(fallback, hard_max)
    context_length = max(1, int(context_length))
    available = context_length - prompt_tokens - max(0, int(reserve))
    if available < 1:
        raise TokenBudgetError(
            f"Prompt estimate ({prompt_tokens}) plus reserve ({reserve}) exceeds "
            f"the loaded context ({context_length}). Reduce the input or review the profile/server context settings.")
    scaled_target = max(fallback, context_length // 4) if scale_to_context else fallback
    return max(1, min(hard_max, scaled_target, available))


def get_next_retry_max_tokens(current, retry_reason, hard_max, multiplier=1.5):
    """Return the next requested completion budget for evidence of truncation."""
    current = max(1, int(current))
    hard_max = max(1, int(hard_max or current))
    if retry_reason not in {"token_truncated", "incomplete_output"}:
        return min(current, hard_max)
    increased = max(current + 1, int(current * multiplier + 0.5))
    return min(increased, hard_max)
