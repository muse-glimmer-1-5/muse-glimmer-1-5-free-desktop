from dataclasses import dataclass

MAX_CONTEXT_TOKENS = 1_000_000
TOKENS_PER_IMAGE = 1024
TOKENS_PER_VIDEO_SECOND = 256


@dataclass(frozen=True)
class ContextBudget:
    prompt_tokens: int
    media_tokens: int
    reserved_output_tokens: int
    remaining_tokens: int
    fits_window: bool


def plan_context_window(
    prompt_tokens: int,
    image_count: int = 0,
    video_seconds: int = 0,
    reserved_output_tokens: int = 8192,
) -> ContextBudget:
    media_tokens = image_count * TOKENS_PER_IMAGE + video_seconds * TOKENS_PER_VIDEO_SECOND
    used = prompt_tokens + media_tokens + reserved_output_tokens
    remaining = MAX_CONTEXT_TOKENS - used
    return ContextBudget(
        prompt_tokens=prompt_tokens,
        media_tokens=media_tokens,
        reserved_output_tokens=reserved_output_tokens,
        remaining_tokens=max(0, remaining),
        fits_window=remaining >= 0,
    )
