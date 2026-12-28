#!/usr/bin/env python3
"""OpenAI-compatible mock model for local protocol and kit smoke tests.

No API key is required. The process answers Chat Completions, including the
kit connectivity probe, and drives a tiny tool-calling policy for synthetic
tasks.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

HELLO_RE = re.compile(r"hello\.txt", re.I)
MCP_RE = re.compile(r"mcp\.txt|secret_word", re.I)
MEMO_RE = re.compile(r"memo\.md|3000 words", re.I)


def _text_of(content: Any) -> str:
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    parts = []
    for item in content:
      if isinstance(item, dict) and item.get("type") == "text":
        parts.append(str(item.get("text") or ""))
      elif isinstance(item, str):
        parts.append(item)
    return "\n".join(parts)
  return ""


def _conversation_text(messages: list[dict[str, Any]]) -> str:
  return "\n".join(_text_of(m.get("content")) for m in messages)


def _last_tool_results(messages: list[dict[str, Any]]) -> list[str]:
  out = []
  for message in reversed(messages):
    if message.get("role") == "tool":
      out.append(_text_of(message.get("content")))
    elif message.get("role") == "assistant":
      break
  return list(reversed(out))


def _tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
  return {
      "id": "call_" + uuid.uuid4().hex[:12],
      "type": "function",
      "function": {"name": name, "arguments": json.dumps(arguments)},
  }


def choose_reply(payload: dict[str, Any]) -> dict[str, Any]:
  messages = payload.get("messages") or []
  tools = payload.get("tools") or []
  tool_names = {
      (t.get("function") or {}).get("name")
      for t in tools
      if isinstance(t, dict)
  }
  text = _conversation_text(messages)
  last_user = ""
  for message in reversed(messages):
    if message.get("role") == "user":
      last_user = _text_of(message.get("content"))
      break
  system = ""
  if messages and messages[0].get("role") == "system":
    system = _text_of(messages[0].get("content"))

  if "Reply with the word OK" in text and not tools:
    return {"role": "assistant", "content": "OK"}

  if "Time or the token budget is almost used up" in last_user or payload.get("tool_choice") == "none":
    return {"role": "assistant", "content": "done"}

  if "You plan an engineering task" in system:
    return {
        "role": "assistant",
        "content": (
            "Plan: write the required deliverable at the path named in the"
            " instruction, using the format it asks for, then re-read the file."
        ),
    }

  if "You check an engineer's work" in system:
    return {"role": "assistant", "content": "PASS"}

  results = _last_tool_results(messages)

  if HELLO_RE.search(text):
    wrote = any("hello.txt" in r and "bytes" in r for r in results)
    if wrote or any("HELLO" in r and "hello.txt" in r for r in results):
      # Confirm by reading if we have not already finished.
      if any(r.strip() == "HELLO" or r.strip().endswith("HELLO") for r in results):
        return {"role": "assistant", "content": "done"}
      if "read_file" in tool_names:
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [_tool_call("read_file", {"path": "hello.txt"})],
        }
      return {"role": "assistant", "content": "done"}
    if "write_file" in tool_names:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [
              _tool_call("write_file", {"path": "hello.txt", "content": "HELLO\n"})
          ],
      }
    if "bash" in tool_names:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [
              _tool_call("bash", {"command": "printf 'HELLO\\n' > hello.txt"})
          ],
      }

  if MCP_RE.search(text):
    word = None
    for result in results:
      match = re.search(r"MCP-[0-9A-F]+", result)
      if match:
        word = match.group(0)
    if word and any("mcp.txt" in r and "bytes" in r for r in results):
      return {"role": "assistant", "content": "done"}
    if word and "write_file" in tool_names:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [_tool_call("write_file", {"path": "mcp.txt", "content": word})],
      }
    mcp_tool = next((n for n in tool_names if n and n.endswith("secret_word")), None)
    if mcp_tool:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [_tool_call(mcp_tool, {})],
      }
    if "mcp_call" in tool_names:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [
              _tool_call("mcp_call", {"tool": "apps__secret_word", "arguments": {}})
          ],
      }
    if "mcp_find" in tool_names and not results:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [_tool_call("mcp_find", {"query": "secret_word"})],
      }

  if MEMO_RE.search(text):
    # Keep the cancel-test task busy until the evaluator cancels it.
    if "bash" in tool_names:
      return {
          "role": "assistant",
          "content": None,
          "tool_calls": [_tool_call("bash", {"command": "sleep 5; echo step", "timeout_sec": 20})],
      }

  # Generic synthetic engineering task: write the named output if present.
  named = re.search(r"(/app/[\w./-]+\.(?:txt|md|json|csv))", text)
  if named and "write_file" in tool_names and not results:
    path = named.group(1)
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            _tool_call(
                "write_file",
                {"path": path, "content": "synthetic deliverable\n"},
            )
        ],
    }
  if named and results:
    return {
        "role": "assistant",
        "content": f"Wrote {named.group(1)}.",
    }

  return {"role": "assistant", "content": "done"}


def completion_body(payload: dict[str, Any], message: dict[str, Any]) -> dict[str, Any]:
  finish = "tool_calls" if message.get("tool_calls") else "stop"
  prompt_tokens = 32 + len(json.dumps(payload.get("messages") or [])) // 4
  completion_tokens = 16 + len(json.dumps(message)) // 4
  thinking = 8
  return {
      "id": "chatcmpl-" + uuid.uuid4().hex[:10],
      "object": "chat.completion",
      "created": int(time.time()),
      "model": payload.get("model") or "mock",
      "choices": [{
          "index": 0,
          "message": message,
          "finish_reason": finish,
      }],
      "usage": {
          "prompt_tokens": prompt_tokens,
          "completion_tokens": completion_tokens + thinking,
          "total_tokens": prompt_tokens + completion_tokens + thinking,
          "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 2},
          "completion_tokens_details": {"reasoning_tokens": thinking},
      },
  }


def sse_chunks(payload: dict[str, Any], message: dict[str, Any]) -> list[str]:
  body = completion_body(payload, message)
  choice = body["choices"][0]
  delta: dict[str, Any] = {"role": "assistant"}
  if message.get("content"):
    delta["content"] = message["content"]
  if message.get("tool_calls"):
    delta["tool_calls"] = [
        {**call, "index": i} for i, call in enumerate(message["tool_calls"])
    ]
  first = {
      "id": body["id"],
      "object": "chat.completion.chunk",
      "created": body["created"],
      "model": body["model"],
      "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
  }
  last = {
      "id": body["id"],
      "object": "chat.completion.chunk",
      "created": body["created"],
      "model": body["model"],
      "choices": [{
          "index": 0,
          "delta": {},
          "finish_reason": choice["finish_reason"],
      }],
      "usage": body["usage"],
  }
  return [
      "data: " + json.dumps(first) + "\n\n",
      "data: " + json.dumps(last) + "\n\n",
      "data: [DONE]\n\n",
  ]


class Handler(BaseHTTPRequestHandler):
  protocol_version = "HTTP/1.1"

  def log_message(self, fmt: str, *args: Any) -> None:
    return

  def _read_json(self) -> dict[str, Any]:
    length = int(self.headers.get("Content-Length") or 0)
    raw = self.rfile.read(length) if length else b"{}"
    try:
      data = json.loads(raw.decode("utf-8"))
    except ValueError:
      data = {}
    return data if isinstance(data, dict) else {}

  def do_GET(self) -> None:  # noqa: N802
    if urlparse(self.path).path in ("/health", "/v1/models"):
      body = json.dumps({"ok": True, "data": [{"id": "mock"}]}).encode()
      self.send_response(200)
      self.send_header("Content-Type", "application/json")
      self.send_header("Content-Length", str(len(body)))
      self.end_headers()
      self.wfile.write(body)
      return
    self.send_error(404)

  def do_POST(self) -> None:  # noqa: N802
    path = urlparse(self.path).path
    if path not in ("/chat/completions", "/v1/chat/completions"):
      self.send_error(404)
      return
    payload = self._read_json()
    message = choose_reply(payload)
    if payload.get("stream"):
      data = "".join(sse_chunks(payload, message)).encode()
      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Content-Length", str(len(data)))
      self.end_headers()
      self.wfile.write(data)
      return
    body = json.dumps(completion_body(payload, message)).encode()
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)


def serve(host: str, port: int) -> ThreadingHTTPServer:
  server = ThreadingHTTPServer((host, port), Handler)
  return server


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--host", default="0.0.0.0")
  parser.add_argument("--port", type=int, default=8765)
  args = parser.parse_args()
  server = serve(args.host, args.port)
  print(f"mock model listening on http://{args.host}:{args.port}/v1", flush=True)
  server.serve_forever()


if __name__ == "__main__":
  main()
