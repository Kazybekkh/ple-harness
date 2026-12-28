from ple_agent.budget import TokenBudget, usage_from_reply
from dev.prices import cost_usd


def test_usage_counts_thinking_and_cache():
  parsed = usage_from_reply({
      "prompt_tokens": 100,
      "completion_tokens": 20,
      "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 5},
      "completion_tokens_details": {"reasoning_tokens": 12},
  })
  assert parsed["input_tokens"] == 100
  assert parsed["cache_read_tokens"] == 40
  assert parsed["thinking_tokens"] == 12
  budget = TokenBudget(cap=1000, wrap_at=900, hard_stop=970)
  budget.add(parsed)
  assert budget.counted == 100 + 20 + 40 + 5
  assert budget.thinking_tokens == 12


def test_thinking_outside_completion_is_billed():
  parsed = usage_from_reply({
      "prompt_tokens": 10,
      "completion_tokens": 4,
      "thoughtsTokenCount": 9,
  })
  assert parsed["output_tokens"] == 13


def test_cost_uses_locked_hydrogen_prices():
  # 1M uncached input at $1.50, 1M output at $7.50
  assert cost_usd("gemini-4-hydrogen", input_tokens=1_000_000, output_tokens=0) == 1.50
  assert cost_usd("google-cloud/gemini-4-hydrogen", input_tokens=0, output_tokens=1_000_000) == 7.50
  cached = cost_usd(
      "gemini-4-hydrogen",
      input_tokens=1_000_000,
      output_tokens=0,
      cache_read_tokens=1_000_000,
  )
  assert cached == 0.075
