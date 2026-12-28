import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
  with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    return sock.getsockname()[1]


def _wait_port(port: int, timeout: float = 10) -> None:
  deadline = time.time() + timeout
  while time.time() < deadline:
    with socket.socket() as sock:
      sock.settimeout(0.2)
      try:
        sock.connect(("127.0.0.1", port))
        return
      except OSError:
        time.sleep(0.05)
  raise TimeoutError(f"port {port} did not open")


@pytest.fixture
def servers(tmp_path):
  model_port = _free_port()
  harness_port = _free_port()
  model = subprocess.Popen(
      [sys.executable, str(ROOT / "dev" / "mock_model.py"), "--host", "127.0.0.1", "--port", str(model_port)],
      cwd=ROOT,
  )
  env = os.environ.copy()
  env.update({
      "PORT": str(harness_port),
      "MODEL_NAME": "mock",
      "MODEL_API": "openai-compatible/mock",
      "MODEL_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
      "MODEL_API_KEY": "mock-local-key",
      "OPENAI_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
      "OPENAI_API_KEY": "mock-local-key",
      "PYTHONUNBUFFERED": "1",
  })
  serve = subprocess.Popen(
      [sys.executable, str(ROOT / "serve.py")],
      cwd=ROOT,
      env=env,
  )
  try:
    _wait_port(model_port)
    _wait_port(harness_port)
    yield harness_port, tmp_path
  finally:
    serve.terminate()
    model.terminate()
    serve.wait(timeout=5)
    model.wait(timeout=5)


def test_smoke_writes_hello(servers):
  port, tmp_path = servers
  work = tmp_path / "app"
  work.mkdir()
  from dev.mock_evaluator import run_against

  instruction = (
      "Create a file named `hello.txt` in the current working directory (`/app`)"
      " whose entire content is the single line:\n\nHELLO\n\nDo not create any"
      " other files. When the file exists, reply with the word done and stop."
  )
  result = asyncio.run(
      run_against(f"ws://127.0.0.1:{port}", work, instruction, timeout_sec=90)
  )
  hello = work / "hello.txt"
  assert hello.is_file(), result.logs
  assert hello.read_text(encoding="utf-8").strip() == "HELLO"
  assert result.final_message
  assert result.usage, "harness should report token usage"


def test_listen_accepts_websocket(servers):
  port, _tmp = servers
  import websockets

  async def ping():
    async with websockets.connect(
        f"ws://127.0.0.1:{port}", max_size=16 * 2**20, ping_interval=None
    ) as ws:
      # The server waits for us to be the evaluator; just confirm the handshake.
      return True

  assert asyncio.run(ping())
