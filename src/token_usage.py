"""Request-scoped token usage tracking for LangChain/Groq LLM calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional


@dataclass
class TokenUsageAccumulator:
    """Accumulates token counts across one or more LLM invocations in a single request."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0

    def add(self, input_tokens: int, output_tokens: int, total_tokens: int) -> None:
        self.input_tokens += max(0, input_tokens)
        self.output_tokens += max(0, output_tokens)
        self.total_tokens += max(0, total_tokens)
        self.llm_calls += 1


_CURRENT_TRACKER: ContextVar[Optional[TokenUsageAccumulator]] = ContextVar(
    "eks_token_usage_tracker",
    default=None,
)


def extract_token_usage(
    response: Any,
    fallback_input_chars: int = 0,
    fallback_output_chars: int = 0,
) -> Dict[str, int]:
    """Extract (input_tokens, output_tokens, total_tokens) from a LangChain AIMessage.

    Falls back to a conservative ~4 chars/token estimate if provider metadata is absent.
    """
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict) and (usage_meta.get("total_tokens") or usage_meta.get("input_tokens") or usage_meta.get("output_tokens")):
        inp = int(usage_meta.get("input_tokens") or 0)
        out = int(usage_meta.get("output_tokens") or 0)
        tot = int(usage_meta.get("total_tokens") or (inp + out))
        return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(token_usage, dict) and (
            token_usage.get("total_tokens") or token_usage.get("prompt_tokens") or token_usage.get("completion_tokens")
        ):
            inp = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
            out = int(token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0)
            tot = int(token_usage.get("total_tokens") or (inp + out))
            return {"input_tokens": inp, "output_tokens": out, "total_tokens": tot}

    # Conservative character-based fallback when provider omits usage metadata
    est_in = max(1, fallback_input_chars // 4) if fallback_input_chars > 0 else 0
    est_out = max(1, fallback_output_chars // 4) if fallback_output_chars > 0 else 0
    est_tot = est_in + est_out
    if est_tot == 0 and response is not None:
        content = getattr(response, "content", "")
        est_out = max(1, len(str(content)) // 4)
        est_tot = est_out
    return {"input_tokens": est_in, "output_tokens": est_out, "total_tokens": est_tot}


def record_response_tokens(
    response: Any,
    fallback_input_chars: int = 0,
    fallback_output_chars: int = 0,
) -> Dict[str, int]:
    """Extract token usage from an LLM response and add it to the active request tracker."""
    usage = extract_token_usage(
        response,
        fallback_input_chars=fallback_input_chars,
        fallback_output_chars=fallback_output_chars,
    )
    tracker = _CURRENT_TRACKER.get()
    if tracker is not None:
        tracker.add(
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        )
    return usage


@contextmanager
def track_token_usage() -> Iterator[TokenUsageAccumulator]:
    """Context manager capturing token usage across all LLM calls in the current context."""
    tracker = TokenUsageAccumulator()
    token = _CURRENT_TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        _CURRENT_TRACKER.reset(token)
