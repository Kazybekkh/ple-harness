"""Locked Stage 2 prices used for development budget tracking.

Values are USD per million tokens from the Kaggle staff pricing post.
Development Gemini API invoices may differ; the runner still uses this table
so comparisons stay aligned with the competition Pareto calculation.
"""

from __future__ import annotations

# model id -> (input, output, cached input or None)
PRICES: dict[str, tuple[float, float, float | None]] = {
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-4-argon": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (1.50, 7.50, 0.15),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "gemma-4-26b": (0.15, 0.60, 0.015),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "gpt-oss-120b": (0.09, 0.36, None),
    "glm-5.2": (1.40, 4.40, 0.14),
    "llama-4-maverick": (0.35, 1.15, None),
}


def normalize_model(name: str) -> str:
  text = name.strip()
  for prefix in ("google-cloud/", "gemini/", "openai-compatible/", "openai/"):
    if text.startswith(prefix):
      text = text[len(prefix) :]
  return text


def cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    thinking_tokens: int = 0,
) -> float:
  """Returns a conservative dollar cost for one task or one call."""
  key = normalize_model(model)
  if key not in PRICES:
    raise KeyError(f"no locked price for model {model}")
  inp, out, cached = PRICES[key]
  cache_read = max(0, cache_read_tokens)
  # Treat uncached input as prompt tokens minus cache reads, never below zero.
  uncached = max(0, input_tokens - cache_read)
  billed_output = output_tokens
  if thinking_tokens and thinking_tokens > output_tokens:
    billed_output = output_tokens + thinking_tokens
  cache_rate = cached if cached is not None else inp
  return (
      uncached * inp
      + cache_read * cache_rate
      + cache_write_tokens * inp
      + billed_output * out
  ) / 1_000_000
