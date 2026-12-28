"""Per-task token accounting, including cache and thinking tokens."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ple_agent import config


def _as_int(value: Any) -> int:
  try:
    if value is None:
      return 0
    return max(0, int(value))
  except (TypeError, ValueError):
    return 0


def usage_from_reply(usage: Any) -> dict[str, int]:
  """Extracts token counts from an OpenAI-style usage object or dict.

  Thinking tokens are counted separately when the endpoint reports them, and
  also added into the Stage 2 total when they are not already inside output.
  """
  if usage is None:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "thinking_tokens": 0,
        "total_tokens": 0,
    }
  if not isinstance(usage, dict):
    extra = getattr(usage, "model_extra", None) or {}
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    usage = {
        "prompt_tokens": getattr(usage, "prompt_tokens", 0),
        "completion_tokens": getattr(usage, "completion_tokens", 0),
        "total_tokens": getattr(usage, "total_tokens", 0),
        "cached_tokens": getattr(prompt_details, "cached_tokens", 0)
        if prompt_details is not None
        else 0,
        "cache_write_tokens": getattr(prompt_details, "cache_write_tokens", 0)
        if prompt_details is not None
        else 0,
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", 0)
        if completion_details is not None
        else 0,
        **{k: extra.get(k) for k in extra},
    }

  prompt = _as_int(usage.get("prompt_tokens") or usage.get("input_tokens"))
  completion = _as_int(
      usage.get("completion_tokens") or usage.get("output_tokens")
  )
  cached = _as_int(
      usage.get("cached_tokens")
      or usage.get("cache_read_tokens")
      or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
  )
  cache_write = _as_int(
      usage.get("cache_write_tokens")
      or usage.get("cache_creation_tokens")
      or (usage.get("prompt_tokens_details") or {}).get("cache_write_tokens")
  )
  thinking = _as_int(
      usage.get("reasoning_tokens")
      or usage.get("thinking_tokens")
      or usage.get("thoughts_token_count")
      or usage.get("thoughtsTokenCount")
      or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
  )
  # If the provider reports thinking outside completion_tokens, bill it as output.
  output = completion
  if thinking and thinking > completion:
    output = completion + thinking
  total = prompt + output + cache_write
  reported = _as_int(usage.get("total_tokens"))
  if reported > total:
    total = reported
  return {
      "input_tokens": prompt,
      "output_tokens": output,
      "cache_read_tokens": cached,
      "cache_write_tokens": cache_write,
      "thinking_tokens": thinking,
      "total_tokens": total,
  }


@dataclass
class TokenBudget:
  """Tracks tokens for one task against the Stage 2 cap."""

  cap: int = config.TOKEN_CAP
  wrap_at: int = config.TOKEN_WRAP_UP
  hard_stop: int = config.TOKEN_HARD_STOP
  calls: int = 0
  input_tokens: int = 0
  output_tokens: int = 0
  cache_read_tokens: int = 0
  cache_write_tokens: int = 0
  thinking_tokens: int = 0
  history: list[dict[str, int]] = field(default_factory=list)

  @property
  def counted(self) -> int:
    """Tokens counted toward the 100M cap: input, output, and cache writes.

    Staff asked participants to plan as if cached reads also count. The
    conservative total therefore includes cache reads as well.
    """
    return (
        self.input_tokens
        + self.output_tokens
        + self.cache_read_tokens
        + self.cache_write_tokens
    )

  def add(self, usage: Any) -> dict[str, int]:
    parsed = usage_from_reply(usage)
    self.calls += 1
    self.input_tokens += parsed["input_tokens"]
    self.output_tokens += parsed["output_tokens"]
    self.cache_read_tokens += parsed["cache_read_tokens"]
    self.cache_write_tokens += parsed["cache_write_tokens"]
    self.thinking_tokens += parsed["thinking_tokens"]
    self.history.append(parsed)
    return parsed

  def should_wrap_up(self) -> bool:
    return self.counted >= self.wrap_at

  def exhausted(self) -> bool:
    return self.counted >= self.hard_stop

  def snapshot(self) -> dict[str, int]:
    return {
        "calls": self.calls,
        "input_tokens": self.input_tokens,
        "output_tokens": self.output_tokens,
        "cache_read_tokens": self.cache_read_tokens,
        "cache_write_tokens": self.cache_write_tokens,
        "thinking_tokens": self.thinking_tokens,
        "counted": self.counted,
        "cap": self.cap,
    }
