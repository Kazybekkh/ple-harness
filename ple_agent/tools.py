"""Tools that act only through the task session protocol."""

from __future__ import annotations

import json
import posixpath
from typing import Any

import taskbridge

from ple_agent import config
from ple_agent.prompts import MCP_CATALOG, MCP_DIRECT


def tool(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


CORE_TOOLS = [
    tool(
        "bash",
        "Run a bash command in the task container and return its exit code and"
        " output. Each call starts a new shell in the working directory.",
        ["command"],
        command={"type": "string"},
        timeout_sec={
            "type": "integer",
            "description": "Stop the command after this many seconds (default 120).",
        },
    ),
    tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    tool(
        "write_file",
        "Create or overwrite a file in the task container. Parent directories"
        " are created.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={
            "type": "boolean",
            "description": "Append instead of overwriting.",
        },
    ),
    tool(
        "edit_file",
        "Replace exact text in a file. old_text must occur exactly once unless"
        " replace_all is true.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
    tool(
        "list_dir",
        "List files under a directory in the task container.",
        ["path"],
        path={"type": "string"},
    ),
]

READ_ONLY_TOOLS = [CORE_TOOLS[0], CORE_TOOLS[1], CORE_TOOLS[4]]

MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task MCP tools that match a"
        " query.",
        ["query"],
        query={"type": "string"},
    ),
    tool(
        "mcp_call",
        "Run one of the task MCP tools.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = config.TOOL_RESULT_CHARS) -> str:
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n"
      f"{text[-(limit - head):]}"
  )


def resolve(workdir: str, path: str) -> str:
  return path if path.startswith("/") else posixpath.join(workdir, path)


class MCPBridge:
  """Discovers and calls task MCP servers through Session.http."""

  def __init__(self, session: taskbridge.Session):
    self.session = session
    self.clients: dict[str, taskbridge.MCPClient] = {}
    self.tools: dict[str, tuple[taskbridge.MCPClient, dict[str, Any]]] = {}
    self.direct = False
    self.prompt = ""

  async def connect(self) -> str:
    if not self.session.mcp_servers:
      return ""
    catalog_lines = []
    schema_chars = 0
    for spec in self.session.mcp_servers:
      name = str(spec.get("name") or "mcp")
      url = spec.get("url")
      if not url:
        continue
      client = taskbridge.MCPClient(self.session, url, client="kazybek-ple")
      try:
        await client.initialize()
        listed = await client.list_tools()
      except Exception as exc:  # MCPError or TaskError
        catalog_lines.append(f"- {name}: unavailable ({exc})")
        continue
      self.clients[name] = client
      names = []
      for item in listed:
        tool_name = item.get("name")
        if not tool_name:
          continue
        exposed = f"{name}__{tool_name}"
        self.tools[exposed] = (client, item)
        names.append(exposed)
        schema_chars += len(json.dumps(item, default=str))
      catalog_lines.append(f"- {name}: " + ", ".join(names) if names else f"- {name}: no tools")
    if not self.tools:
      self.prompt = "\nThe task listed MCP servers, but none answered."
      return self.prompt
    if (
        len(self.tools) + len(CORE_TOOLS) <= config.MAX_TOOLS
        and schema_chars <= config.DIRECT_MCP_CHARS
    ):
      self.direct = True
      self.prompt = MCP_DIRECT
    else:
      self.prompt = MCP_CATALOG.format(catalog="\n".join(catalog_lines))
    return self.prompt

  def function_tools(self) -> list[dict[str, Any]]:
    if not self.tools:
      return []
    if not self.direct:
      return list(MCP_TOOLS)
    out = []
    for exposed, (_client, spec) in self.tools.items():
      schema = spec.get("inputSchema") or {"type": "object", "properties": {}}
      out.append({
          "type": "function",
          "function": {
              "name": exposed[:64],
              "description": spec.get("description") or exposed,
              "parameters": schema
              if isinstance(schema, dict)
              else {"type": "object", "properties": {}},
          },
      })
    return out

  def find(self, query: str) -> str:
    query = query.lower().strip()
    hits = []
    for name, (_client, spec) in self.tools.items():
      blob = f"{name} {spec.get('description', '')}".lower()
      if not query or query in blob or any(part in blob for part in query.split()):
        hits.append(
            json.dumps(
                {
                    "name": name,
                    "description": spec.get("description"),
                    "parameters": spec.get("inputSchema"),
                },
                default=str,
            )
        )
      if len(hits) >= 12:
        break
    return "\n".join(hits) if hits else "no matching MCP tools"

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    if name not in self.tools:
      # Allow unprefixed names when unique.
      matches = [key for key in self.tools if key.endswith("__" + name) or key == name]
      if len(matches) == 1:
        name = matches[0]
      else:
        return f"error: no MCP tool named {name!r}; use mcp_find"
    client, spec = self.tools[name]
    result = await client.call_tool(spec["name"], arguments or {})
    parts = []
    content = result.get("content") if isinstance(result.get("content"), list) else []
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      else:
        parts.append(json.dumps(item, default=str)[: config.TOOL_RESULT_CHARS])
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"], default=str))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Toolbox:
  def __init__(
      self,
      session: taskbridge.Session,
      mcp: MCPBridge,
      *,
      writable: bool,
      finish_margin: float,
  ):
    self.session = session
    self.mcp = mcp
    self.writable = writable
    self.finish_margin = finish_margin

  def schemas(self) -> list[dict[str, Any]]:
    tools = list(CORE_TOOLS if self.writable else READ_ONLY_TOOLS)
    tools.extend(self.mcp.function_tools())
    return tools[: config.MAX_TOOLS]

  async def run(self, name: str, args: dict[str, Any]) -> str:
    await self.session.log(f"{name} {json.dumps(args, default=str)[:400]}")
    try:
      if name == "mcp_call":
        tool_name = str(args.get("tool", ""))
        raw = args.get("arguments") or {}
        if isinstance(raw, str):
          raw = json.loads(raw)
        return clip(await self.mcp.call(tool_name, raw if isinstance(raw, dict) else {}))
      if name == "mcp_find":
        return self.mcp.find(str(args.get("query", "")))
      if name in self.mcp.tools:
        return clip(await self.mcp.call(name, args))
      if name == "bash":
        return clip(await self._bash(str(args["command"]), args.get("timeout_sec", 120)))
      if name == "read_file":
        return clip(await self._read(str(args["path"])))
      if name == "list_dir":
        return clip(await self._list(str(args.get("path") or self.session.workdir)))
      if not self.writable:
        return f"error: {name} is not available in this read-only step"
      if name == "write_file":
        return await self._write(
            str(args["path"]), str(args.get("content", "")), bool(args.get("append"))
        )
      if name == "edit_file":
        return await self._edit(
            str(args["path"]),
            str(args.get("old_text", "")),
            str(args.get("new_text", "")),
            bool(args.get("replace_all")),
        )
      return f"error: there is no tool named {name}"
    except taskbridge.TaskError as exc:
      return f"error: {exc}"
    except (KeyError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  async def _bash(self, command: str, timeout_sec: Any) -> str:
    cap = int(self.session.limits.get("exec_timeout_sec") or 600)
    left = self.session.time_left()
    if left is not None:
      cap = min(cap, max(1, int(left - self.finish_margin)))
    try:
      timeout = int(timeout_sec or 120)
    except (TypeError, ValueError):
      timeout = 120
    timeout = max(1, min(timeout, cap))
    result = await self.session.exec(command, timeout)
    note = " (timed out)" if result.get("timed_out") else ""
    truncated = " (truncated)" if result.get("truncated") else ""
    return (
        f"exit code {result['exit_code']}{note}{truncated}\n"
        f"{result.get('output') or '(no output)'}"
    )

  async def _read(self, path: str) -> str:
    data = await self.session.read_file(resolve(self.session.workdir, path))
    if b"\0" in data[:8192]:
      return (
          f"{path} is a binary file ({len(data)} bytes); inspect it with bash"
          " using python3 or the tools already in the container"
      )
    return data.decode("utf-8", "replace") or "(empty file)"

  async def _list(self, path: str) -> str:
    target = resolve(self.session.workdir, path)
    result = await self.session.exec(
        f"ls -la -- {json.dumps(target)}", 60
    )
    return f"exit code {result['exit_code']}\n{result.get('output') or '(no output)'}"

  async def _write(self, path: str, content: str, append: bool) -> str:
    size = await self.session.write_file(
        resolve(self.session.workdir, path), content, append=append
    )
    return f"{path} now holds {size} bytes"

  async def _edit(
      self, path: str, old_text: str, new_text: str, replace_all: bool
  ) -> str:
    full = resolve(self.session.workdir, path)
    text = (await self.session.read_file(full)).decode("utf-8")
    count = text.count(old_text) if old_text else 0
    if count == 0:
      return f"error: old_text was not found in {path}"
    if count > 1 and not replace_all:
      return (
          f"error: old_text occurs {count} times in {path}; add context or set"
          " replace_all"
      )
    await self.session.write_file(
        full, text.replace(old_text, new_text, -1 if replace_all else 1)
    )
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"
