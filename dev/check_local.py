#!/usr/bin/env python3
"""Local checks that do not need paid credentials.

Runs kit validate when the official kit is present, then protocol and smoke
tests against the mock model. Full kit check needs Docker and a mock overlay.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_kit() -> Path | None:
  for path in (
      Path(os.environ["PLE_KIT"]) if os.environ.get("PLE_KIT") else None,
      Path("/home/ubuntu/ple-deps/ple"),
      ROOT.parent / "ple",
  ):
    if path and (path / "kit").is_dir():
      return path
  return None


def run(cmd: list[str], **kwargs) -> int:
  print("+", " ".join(cmd), flush=True)
  return subprocess.call(cmd, **kwargs)


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--kit-check", action="store_true")
  parser.add_argument("--cancel-test", action="store_true")
  args = parser.parse_args()
  rc = 0
  kit = find_kit()
  if kit is None:
    print("kit checkout not found; skipping kit validate")
  else:
    rc = run(["uv", "run", "python", "-m", "kit", "validate", str(ROOT)], cwd=kit) or rc

  rc = run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT) or rc

  if args.kit_check:
    if kit is None:
      print("cannot run kit check without the official kit")
      return 1
    mock = subprocess.Popen(
        [sys.executable, str(ROOT / "dev" / "mock_model.py"), "--host", "0.0.0.0", "--port", "8765"],
        cwd=ROOT,
    )
    time.sleep(0.4)
    overlay = Path(tempfile.mkdtemp(prefix="ple-kit-check-"))
    try:
      for name in (
          "submission.yaml",
          "serve.py",
          "harness.py",
          "taskbridge.py",
          "requirements.txt",
          "LICENSE",
          "README.md",
      ):
        shutil.copy2(ROOT / name, overlay / name)
      shutil.copytree(ROOT / "ple_agent", overlay / "ple_agent")
      text = (overlay / "submission.yaml").read_text(encoding="utf-8")
      text = text.replace(
          "model_api: google-cloud/gemini-4-hydrogen",
          "model_api: openai-compatible/mock\nmodel_base_url: https://llm.example.org/v1",
      )
      (overlay / "submission.yaml").write_text(text, encoding="utf-8")
      subprocess.check_call(["git", "init", "-q"], cwd=overlay)
      subprocess.check_call(["git", "add", "-A"], cwd=overlay)
      subprocess.check_call(
          ["git", "-c", "user.email=dev@example.invalid", "-c", "user.name=dev", "commit", "-qm", "overlay"],
          cwd=overlay,
      )
      cmd = [
          "uv",
          "run",
          "python",
          "-m",
          "kit",
          "check",
          str(overlay),
          "--model-base-url",
          "http://127.0.0.1:8765/v1",
      ]
      if args.cancel_test:
        cmd.append("--cancel-test")
      env = os.environ.copy()
      env["MODEL_API_KEY"] = "mock-local-key"
      rc = run(cmd, cwd=kit, env=env) or rc
    finally:
      mock.terminate()
      mock.wait(timeout=5)
      shutil.rmtree(overlay, ignore_errors=True)
  return rc


if __name__ == "__main__":
  raise SystemExit(main())
