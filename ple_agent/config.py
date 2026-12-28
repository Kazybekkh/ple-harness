"""Runtime settings read from the evaluator-injected environment."""

from __future__ import annotations

import os

MODEL = os.environ.get("MODEL_NAME") or os.environ.get("MODEL_API", "").split("/")[-1]
MODEL_API = os.environ.get("MODEL_API", "")
BASE_URL = os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
API_KEY = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "none"

MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
XHIGH_MODELS = ("gemini-4-neon", "gemini-4-hydrogen", "gemini-helium")


def reasoning_effort(model: str | None = None) -> str:
  override = os.environ.get("REASONING_EFFORT", "").strip()
  if override:
    return override
  name = (model or MODEL).lower()
  if any(token in name for token in XHIGH_MODELS):
    return "xhigh"
  if any(token in name for token in MAX_EFFORT_MODELS):
    return "max"
  return "high"


MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32768"))
COMPACT_AT_TOKENS = int(os.environ.get("COMPACT_AT_TOKENS", "120000"))
TOKEN_CAP = int(os.environ.get("TOKEN_CAP", "100000000"))
WRAP_UP_SEC = int(os.environ.get("WRAP_UP_SEC", "180"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "info")

# Soft stop: leave room for a wrap-up call before the 100M Stage 2 cap.
TOKEN_WRAP_UP = int(TOKEN_CAP * 0.90)
TOKEN_HARD_STOP = int(TOKEN_CAP * 0.97)

PLAN_SHARE = 0.10
CHECK_SHARE = 0.22
MIN_STEP_SEC = 90
MAX_FIX_ROUNDS = 2
KEEP_RECENT_RESULTS = 10
TOOL_RESULT_CHARS = 24_000
DIRECT_MCP_CHARS = 36_000
MAX_TOOLS = 128
RETRY_WAITS = (5, 15, 30, 60, 120)
MIN_OUTPUT = 1024
CACHE_MARK = "claude" in MODEL.lower()
