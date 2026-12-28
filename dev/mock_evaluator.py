#!/usr/bin/env python3
"""Minimal evaluator that speaks protocol version 1 against a local workdir.

Used by tests. It is not part of the runtime harness.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from typing import Any

import websockets


class MockEvaluator:
  def __init__(self, workdir: Path, instruction: str, timeout_sec: int = 120):
    self.workdir = workdir
    self.instruction = instruction
    self.timeout_sec = timeout_sec
    self.final_message = ""
    self.usage: list[dict[str, Any]] = []
    self.logs: list[str] = []
    self.requests: list[str] = []

  def _resolve(self, path: str) -> Path:
    raw = Path(path)
    if raw.is_absolute():
      # Map container /app onto the local workdir.
      text = str(raw)
      if text == "/app" or text.startswith("/app/"):
        return self.workdir / text[len("/app") :].lstrip("/")
      return Path(path)
    return self.workdir / path

  async def handle(self, ws: Any) -> None:
    task = {
        "type": "task",
        "protocol": 1,
        "session": "mocksession0001",
        "instruction": self.instruction,
        "workdir": "/app",
        "limits": {
            "agent_timeout_sec": self.timeout_sec,
            "exec_timeout_sec": 60,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
    }
    await ws.send(json.dumps(task))
    async for raw in ws:
      message = json.loads(raw)
      kind = message.get("type")
      if kind == "log":
        self.logs.append(str(message.get("text") or ""))
        continue
      if kind == "usage":
        self.usage.append(message)
        continue
      if kind == "done":
        self.final_message = str(message.get("final_message") or "")
        return
      if kind == "error":
        self.final_message = str(message.get("message") or "")
        return
      req_id = message.get("id")
      self.requests.append(kind)
      try:
        result = await self._dispatch(message)
      except Exception as exc:  # keep the session alive like the real evaluator
        result = {"ok": False, "error": str(exc)}
      result["type"] = "result"
      result["id"] = req_id
      await ws.send(json.dumps(result))

  async def _dispatch(self, message: dict[str, Any]) -> dict[str, Any]:
    kind = message.get("type")
    if kind == "exec":
      proc = await asyncio.create_subprocess_shell(
          message["command"],
          cwd=self.workdir,
          stdout=asyncio.subprocess.PIPE,
          stderr=asyncio.subprocess.STDOUT,
      )
      try:
        out, _ = await asyncio.wait_for(
            proc.communicate(), timeout=float(message.get("timeout_sec") or 30)
        )
        timed_out = False
        code = proc.returncode or 0
      except asyncio.TimeoutError:
        proc.kill()
        out, _ = await proc.communicate()
        timed_out = True
        code = 124
      text = out.decode("utf-8", "replace")
      return {
          "exit_code": code,
          "output": text,
          "truncated": False,
          "timed_out": timed_out,
      }
    if kind == "read_file":
      path = self._resolve(message["path"])
      data = path.read_bytes()
      return {
          "ok": True,
          "content_b64": base64.b64encode(data).decode(),
          "size": len(data),
          "truncated": False,
      }
    if kind == "write_file":
      path = self._resolve(message["path"])
      path.parent.mkdir(parents=True, exist_ok=True)
      data = base64.b64decode(message.get("content_b64") or "")
      if message.get("append") and path.exists():
        with path.open("ab") as handle:
          handle.write(data)
      else:
        path.write_bytes(data)
      return {"ok": True, "size": path.stat().st_size}
    if kind == "http":
      return {"ok": False, "error": "no MCP servers in this mock task"}
    return {"ok": False, "error": f"unknown type {kind}"}


async def run_against(
    ws_url: str, workdir: Path, instruction: str, timeout_sec: int = 120
) -> MockEvaluator:
  evaluator = MockEvaluator(workdir, instruction, timeout_sec)
  async with websockets.connect(ws_url, max_size=16 * 2**20, ping_interval=None) as ws:
    await evaluator.handle(ws)
  return evaluator


def main() -> None:
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument("--url", required=True)
  parser.add_argument("--workdir", required=True)
  parser.add_argument("--instruction", required=True)
  args = parser.parse_args()
  workdir = Path(args.workdir)
  workdir.mkdir(parents=True, exist_ok=True)
  result = asyncio.run(run_against(args.url, workdir, args.instruction))
  print(json.dumps({"final_message": result.final_message, "usage": result.usage}))


if __name__ == "__main__":
  main()
