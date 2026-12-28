"""Plan, work, verify, and repair loop for one PLE task.

The evaluator starts serve.py, which calls solve(session). This module works
only through the task session and the declared model.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import openai
import taskbridge

from ple_agent import config
from ple_agent.budget import TokenBudget
from ple_agent.model import CONTEXT_FULL, ModelClient, estimate_tokens, parse_arguments
from ple_agent.prompts import PLANNER, SUMMARY_PROMPT, VERIFIER, WORKER, WRAP_UP
from ple_agent.tools import MCPBridge, Toolbox, clip


def _minutes(session: taskbridge.Session) -> str:
  left = session.time_left()
  return str(int(left / 60)) if left else "unlimited"


def _time_note(session: taskbridge.Session) -> str:
  left = session.time_left()
  if left is None:
    return ""
  return f"\n[{max(0, int(left // 60))} minutes left]"


class Agent:
  """One task: survey, draft, verify, and wrap up before the deadline."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.budget = TokenBudget()
    self.model = ModelClient(self.budget)
    self.mcp = MCPBridge(session)
    left = session.time_left()
    self.total = left if left is not None else 21600.0
    self.finish_margin = (
        config.WRAP_UP_SEC
        if left is None
        else min(config.WRAP_UP_SEC, max(left, 0) / 4)
    )
    self.plan = ""
    self.summary = "No deliverable summary yet."

  def _reserve_until(self, seconds_left_target: float) -> float:
    """Seconds before the task deadline at which this step should wrap up."""
    return max(self.finish_margin, seconds_left_target)

  async def run(self) -> str:
    print(
        f"task: workdir {self.session.workdir}, model {config.MODEL},"
        f" {len(self.session.mcp_servers)} MCP server(s)",
        file=sys.stderr,
    )
    mcp_prompt = await self.mcp.connect()
    short = self.total < 600
    if not short:
      self.plan = await self._role(
          "planner",
          PLANNER.format(workdir=self.session.workdir),
          writable=False,
          mcp_prompt="",
          reserve=self._reserve_until(self.total * (1 - config.PLAN_SHARE)),
      )
    worker_reserve = (
        self.finish_margin if short else self._reserve_until(self.total * config.CHECK_SHARE)
    )
    worker_user = self.session.instruction
    if self.plan:
      worker_user += "\n\nPlan:\n" + self.plan
    self.summary = await self._role(
        "worker",
        WORKER.format(
            workdir=self.session.workdir,
            mcp=mcp_prompt,
            minutes=_minutes(self.session),
        ),
        writable=True,
        mcp_prompt=mcp_prompt,
        reserve=worker_reserve,
        user=worker_user,
    )
    if short:
      return self.summary or self.session.final_message
    rounds = 0
    while rounds < config.MAX_FIX_ROUNDS:
      left = self.session.time_left()
      if left is not None and left < max(config.MIN_STEP_SEC, self.finish_margin + 30):
        break
      if self.budget.should_wrap_up():
        break
      verdict = await self._role(
          "verifier",
          VERIFIER.format(workdir=self.session.workdir),
          writable=False,
          mcp_prompt="",
          reserve=self._reserve_until(self.total * 0.10),
          user=(
              self.session.instruction
              + "\n\nPlan:\n"
              + (self.plan or "(no separate plan)")
              + "\n\nEngineer summary:\n"
              + self.summary
          ),
      )
      if verdict.strip().upper().startswith("PASS"):
        break
      rounds += 1
      left = self.session.time_left()
      if left is not None and left < max(config.MIN_STEP_SEC, self.finish_margin + 30):
        break
      self.summary = await self._role(
          "fixer",
          WORKER.format(
              workdir=self.session.workdir,
              mcp=mcp_prompt,
              minutes=_minutes(self.session),
          ),
          writable=True,
          mcp_prompt=mcp_prompt,
          reserve=self.finish_margin,
          user=(
              self.session.instruction
              + "\n\nA reviewer found these gaps. Fix them, then summarize"
              " again:\n"
              + verdict
          ),
      )
    await self.session.log(f"budget {json.dumps(self.budget.snapshot())}")
    return self.summary or self.session.final_message or "Finished with the files on disk."

  async def _role(
      self,
      name: str,
      system: str,
      *,
      writable: bool,
      mcp_prompt: str,
      reserve: float,
      user: str | None = None,
  ) -> str:
    await self.session.log(f"role {name}")
    toolbox = Toolbox(
        self.session, self.mcp, writable=writable, finish_margin=self.finish_margin
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user or self.session.instruction},
    ]
    tools = toolbox.schemas()
    nudges = 0
    head = ""
    last_text = ""
    while True:
      if self.session.cancelled.is_set():
        raise taskbridge.Cancelled()
      left = self.session.time_left()
      wrap = (
          (left is not None and left < reserve)
          or self.budget.should_wrap_up()
          or self.budget.exhausted()
      )
      if wrap and (not messages or messages[-1].get("content") != WRAP_UP):
        messages.append({"role": "user", "content": WRAP_UP})
      if estimate_tokens(messages) > config.COMPACT_AT_TOKENS:
        await self._compact(messages)
      try:
        reply = await self.model.complete(
            messages,
            [] if wrap else tools,
            tool_choice="none" if wrap else "auto",
            session=self.session,
            reserve=self.finish_margin if wrap else min(reserve, max(self.finish_margin, 30)),
        )
      except taskbridge.Cancelled:
        raise
      except (openai.APIError, asyncio.TimeoutError) as exc:
        if CONTEXT_FULL.search(str(exc)):
          if await self._compact(messages, force=True):
            continue
        await self.session.log(f"{name} model error: {str(exc)[:240]}")
        return last_text or self.session.final_message or self.summary
      text = head + (reply.text or "")
      if text:
        last_text = text
        self.session.final_message = text
      turn = reply.assistant_message()
      cut = reply.finish == "length"
      if wrap or not reply.calls:
        if wrap or (text and not cut) or nudges >= 3:
          return text or last_text or self.summary
        nudges += 1
        head = text
        if reply.text:
          messages.append(turn)
        messages.append({
            "role": "user",
            "content": (
                "Your reply was cut off; continue where it stopped."
                if cut
                else "Continue the task, and finish with your summary."
            ),
        })
        continue
      nudges, head = 0, ""
      messages.append(turn)
      for call in turn.get("tool_calls") or []:
        function = dict(call.get("function") or {})
        parsed = parse_arguments(function)
        if isinstance(parsed, str):
          content = parsed
        else:
          content = await toolbox.run(function.get("name") or "", parsed)
        messages.append({
            "role": "tool",
            "tool_call_id": call.get("id") or "call",
            "content": clip(content) + _time_note(self.session),
        })
      if self.budget.exhausted():
        messages.append({"role": "user", "content": WRAP_UP})

  async def _compact(
      self, messages: list[dict[str, Any]], force: bool = False
  ) -> bool:
    results = [
        (n, m) for n, m in enumerate(messages) if m.get("role") == "tool"
    ]
    keep = 0 if force else config.KEEP_RECENT_RESULTS
    cuts = 0
    for _n, message in results[:-keep] if keep else results:
      content = message.get("content") or ""
      if len(content) > 600:
        message["content"] = (
            content[:400]
            + "\n[... removed to save context; run the tool again if needed ...]"
        )
        cuts += 1
    if cuts:
      await self.session.log(f"context: cut {cuts} old tool results")
      if not force or estimate_tokens(messages) <= config.COMPACT_AT_TOKENS:
        return True
    cut = len(messages) - 6
    while cut > 3 and messages[cut].get("role") == "tool":
      cut -= 1
    if cut < 8:
      return bool(cuts)
    try:
      notes = await self.model.complete(
          messages[:cut] + [{"role": "user", "content": SUMMARY_PROMPT}],
          [],
          tool_choice="none",
          session=self.session,
          reserve=self.finish_margin,
      )
    except (openai.APIError, asyncio.TimeoutError) as exc:
      await self.session.log(f"context: notes failed ({str(exc)[:200]})")
      return bool(cuts)
    text = (notes.text or "").strip()
    if not text:
      return bool(cuts)
    kept = messages[cut:]
    messages[:] = (
        messages[:2]
        + [{
            "role": "user",
            "content": (
                "Your notes on the work so far (earlier turns were removed to"
                " save context):\n"
                + text
            ),
        }]
        + kept
    )
    await self.session.log(f"context: replaced {cut - 2} messages with notes")
    return True


async def solve(session: taskbridge.Session) -> str:
  try:
    return await Agent(session).run()
  except taskbridge.Cancelled:
    return session.final_message or "Stopped after cancel; files already written remain."
