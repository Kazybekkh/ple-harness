"""OpenAI-compatible streaming client for the evaluator-injected model."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any

import openai

from ple_agent import config
from ple_agent.budget import TokenBudget, usage_from_reply

CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}


class StreamCut(Exception):
  """The stream ended without a finish reason."""


def extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any) -> Any:
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: merged(old.get(k), v) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def marked(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  if not config.CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    message, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **message,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**message, "cache_control": {"type": "ephemeral"}}
  return out


@dataclass
class Reply:
  text: str = ""
  reasoning: str = ""
  finish: str | None = None
  usage: Any = None
  extra: dict[str, Any] = field(default_factory=dict)
  calls: dict[int, dict[str, Any]] = field(default_factory=dict)

  def add_call(self, part: Any) -> None:
    index = getattr(part, "index", 0) or 0
    call = self.calls.setdefault(
        index,
        {"id": "", "name": "", "arguments": "", "extra": {}, "function_extra": {}},
    )
    if getattr(part, "id", None):
      call["id"] = part.id
    function = getattr(part, "function", None)
    if function is not None:
      if getattr(function, "name", None):
        call["name"] += function.name
      if getattr(function, "arguments", None):
        call["arguments"] += function.arguments
      call["function_extra"] = merged(
          call["function_extra"], extra_fields(function, FUNCTION_FIELDS)
      )
    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))

  def assistant_message(self) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": self.text or None}
    if self.calls:
      tool_calls = []
      for index in sorted(self.calls):
        call = self.calls[index]
        item = {
            "id": call["id"] or f"call_{index}",
            "type": "function",
            "function": {
                "name": call["name"].split("<|")[0].strip(),
                "arguments": call["arguments"] or "{}",
                **call["function_extra"],
            },
            **call["extra"],
        }
        tool_calls.append(item)
      message["tool_calls"] = tool_calls
    if self.reasoning:
      message["reasoning_content"] = self.reasoning
    message.update(self.extra)
    return message


class ModelClient:
  """Streams Chat Completions and retries transient failures."""

  def __init__(self, budget: TokenBudget):
    self.budget = budget
    self.client = openai.AsyncOpenAI(
        base_url=config.BASE_URL,
        api_key=config.API_KEY,
        max_retries=0,
        timeout=900,
    )
    self.token_limit = "max_completion_tokens"
    self.effort = {"reasoning_effort": config.reasoning_effort()}
    self.include_usage = True
    self.output_ceiling = config.MAX_OUTPUT_TOKENS

  async def complete(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      *,
      tool_choice: str = "auto",
      session: Any = None,
      reserve: float = config.WRAP_UP_SEC,
  ) -> Reply:
    waits = iter(config.RETRY_WAITS)
    while True:
      try:
        reply = await self._stream(
            messages, tools, tool_choice, session, reserve
        )
        if reply.finish is None:
          raise StreamCut("the stream ended without a finish reason")
        if reply.usage is not None:
          parsed = self.budget.add(reply.usage)
          if session is not None:
            await session.usage(
                config.MODEL,
                parsed["input_tokens"],
                parsed["output_tokens"],
                parsed["cache_read_tokens"],
            )
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and self._remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure: Exception = exc
      except StreamCut as exc:
        failure = exc
      except openai.APIError as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = session.time_left() if session is not None else None
      if left is not None and left - wait < reserve:
        raise failure
      if session is not None:
        await session.log(
            f"model call failed ({str(failure)[:240]}); again in {wait}s"
        )
      await asyncio.sleep(wait)

  def _remedy(self, error: str) -> bool:
    if self.token_limit == "max_completion_tokens" and (
        "max_completion_tokens" in error and UNSUPPORTED.search(error)
    ):
      self.token_limit = "max_tokens"
      return True
    if self.effort and re.search(r"reasoning[._]effort", error):
      self.effort = {}
      return True
    if self.include_usage and "stream_options" in error:
      self.include_usage = False
      return True
    if UNSUPPORTED.search(error):
      return False
    stated = re.search(
        r"at most (\d+)|maximum (?:allowed )?(?:number of )?(?:output|"
        r"completion) tokens (?:is |of )?(\d+)",
        error,
        re.I,
    )
    if stated:
      new = int(next(g for g in stated.groups() if g))
      if config.MIN_OUTPUT <= new < self.output_ceiling:
        self.output_ceiling = new
        return True
    return False

  async def _stream(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
      session: Any,
      reserve: float,
  ) -> Reply:
    left = session.time_left() if session is not None else None
    reply = Reply()
    kwargs: dict[str, Any] = {
        "model": config.MODEL,
        "messages": marked(messages),
        "stream": True,
        **self.effort,
        self.token_limit: self.output_ceiling,
    }
    if tools:
      kwargs["tools"] = tools
      kwargs["tool_choice"] = tool_choice
    elif tool_choice == "none":
      kwargs["tool_choice"] = "none"
    if self.include_usage:
      kwargs["stream_options"] = {"include_usage": True}

    async def read() -> None:
      stream = await self.client.chat.completions.create(**kwargs)
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        choice = chunk.choices[0]
        delta = choice.delta
        reply.finish = choice.finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = merged(reply.extra, extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    try:
      timeout = None if left is None else max(1.0, left - reserve)
      await asyncio.wait_for(read(), timeout)
    except asyncio.TimeoutError as exc:
      if session is not None and reply.text:
        session.final_message = reply.text
      raise StreamCut("stream cut off before the wrap-up window") from exc
    return reply


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  def reject(constant: str) -> None:
    raise ValueError(f"{constant} is not valid JSON")

  try:
    args = json.loads(call.get("arguments") or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("the arguments must be a JSON object")
    call["arguments"] = json.dumps(args, ensure_ascii=False)
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return (
        f"error: the arguments are not a valid JSON object ({exc}); send the"
        " call again"
    )


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
  return sum(len(json.dumps(m, default=str)) for m in messages) // 4
