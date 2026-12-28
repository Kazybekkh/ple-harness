#!/usr/bin/env python3
"""Budgeted development eval runner. Not imported by the runtime harness.

Uses the official kit's eval/run.py. Reads credentials only from the
environment: GOOGLE_API_KEY and HF_TOKEN. Enforces a dollar cap and stops
before starting a task that would exceed it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from dev.prices import cost_usd, normalize_model

DEFAULT_MODELS = ("gemini-4-hydrogen", "gemini-3.8-flash")
DEFAULT_CAP = 50.0
# Conservative reserve before any task has finished, in USD.
DEFAULT_RESERVE = 6.0


def find_kit(explicit: str | None) -> Path:
  candidates = []
  if explicit:
    candidates.append(Path(explicit))
  env = os.environ.get("PLE_KIT")
  if env:
    candidates.append(Path(env))
  candidates.extend([
      ROOT.parent / "ple",
      Path("/home/ubuntu/ple-deps/ple"),
      Path.home() / "ple",
  ])
  for path in candidates:
    if (path / "eval" / "run.py").is_file() and (path / "kit").is_dir():
      return path.resolve()
  raise SystemExit(
      "official kit not found. Clone https://github.com/google-research/ple"
      " outside this repo and set PLE_KIT to that checkout."
  )


def require_env() -> dict[str, str]:
  google = os.environ.get("GOOGLE_API_KEY", "").strip()
  hf = os.environ.get("HF_TOKEN", "").strip()
  missing = [name for name, value in (("GOOGLE_API_KEY", google), ("HF_TOKEN", hf)) if not value]
  if missing:
    raise SystemExit(
        "missing environment variables: "
        + ", ".join(missing)
        + ". This runner reads credentials only from the environment."
    )
  return {"GOOGLE_API_KEY": google, "HF_TOKEN": hf}


def load_dev_tasks(kit: Path) -> list[str]:
  text = (kit / "eval" / "dev_set.yaml").read_text(encoding="utf-8")
  ids = []
  for line in text.splitlines():
    stripped = line.strip()
    if stripped.startswith("- id:"):
      ids.append(stripped.split(":", 1)[1].strip())
  if not ids:
    raise SystemExit(f"no task ids found in {kit / 'eval' / 'dev_set.yaml'}")
  return ids


def tokens_from_task(row: dict[str, Any]) -> dict[str, int]:
  raw = row.get("tokens") or {}
  thinking = int(raw.get("thinking") or raw.get("reasoning") or 0)
  return {
      "input_tokens": int(raw.get("input") or 0),
      "output_tokens": int(raw.get("output") or 0),
      "cache_read_tokens": int(raw.get("cache") or 0),
      "cache_write_tokens": int(raw.get("cache_write") or 0),
      "thinking_tokens": thinking,
  }


def task_cost(model: str, row: dict[str, Any]) -> float:
  counts = tokens_from_task(row)
  return cost_usd(model, **counts)


def patch_submission(entry: Path, model: str) -> str:
  path = entry / "submission.yaml"
  original = path.read_text(encoding="utf-8")
  lines = []
  replaced = False
  for line in original.splitlines(keepends=True):
    if line.startswith("model_api:"):
      lines.append(f"model_api: gemini/{normalize_model(model)}\n")
      replaced = True
    else:
      lines.append(line)
  if not replaced:
    raise SystemExit("submission.yaml has no model_api line")
  path.write_text("".join(lines), encoding="utf-8")
  return original


def restore_submission(entry: Path, original: str) -> None:
  (entry / "submission.yaml").write_text(original, encoding="utf-8")


def latest_results(run_root: Path) -> Path | None:
  files = sorted(run_root.glob("**/results.json"), key=lambda p: p.stat().st_mtime)
  return files[-1] if files else None


def run_one_task(
    kit: Path,
    entry: Path,
    task_id: str,
    out: Path,
    env: dict[str, str],
    trials: int,
) -> dict[str, Any]:
  cmd = [
      "uv",
      "run",
      "python",
      "eval/run.py",
      str(entry),
      "--tasks",
      task_id,
      "--trials",
      str(trials),
      "--out",
      str(out),
  ]
  print("running:", " ".join(cmd), flush=True)
  proc = subprocess.run(cmd, cwd=kit, env=env, check=False)
  results_path = out / "results.json"
  if not results_path.is_file():
    raise SystemExit(f"eval produced no results.json for {task_id} (exit {proc.returncode})")
  data = json.loads(results_path.read_text(encoding="utf-8"))
  data["_exit"] = proc.returncode
  return data


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--kit", help="path to a google-research/ple checkout")
  parser.add_argument("--entry", default=str(ROOT), help="harness repository")
  parser.add_argument(
      "--models",
      default=",".join(DEFAULT_MODELS),
      help="comma-separated model ids for a comparison, e.g. gemini-4-hydrogen,gemini-3.8-flash",
  )
  parser.add_argument("--tasks", help="comma-separated dev task ids (default: all 29)")
  parser.add_argument("--budget-usd", type=float, default=DEFAULT_CAP)
  parser.add_argument("--reserve-usd", type=float, default=DEFAULT_RESERVE)
  parser.add_argument("--trials", type=int, default=1)
  parser.add_argument(
      "--out",
      default=str(ROOT / "runs" / "dev-eval"),
      help="directory for ledgers and kit run folders (gitignored)",
  )
  parser.add_argument(
      "--judge-model",
      default="",
      help="optional JUDGE_MODEL; defaults to the model under test",
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="print the plan and exit without calling the kit or any API",
  )
  args = parser.parse_args()

  kit = find_kit(args.kit)
  entry = Path(args.entry).resolve()
  models = [normalize_model(m) for m in args.models.split(",") if m.strip()]
  tasks = (
      [t.strip() for t in args.tasks.split(",") if t.strip()]
      if args.tasks
      else load_dev_tasks(kit)
  )
  out_root = Path(args.out).resolve()
  ledger_path = out_root / "ledger.json"

  print(f"kit: {kit}")
  print(f"entry: {entry}")
  print(f"models: {', '.join(models)}")
  print(f"tasks: {len(tasks)}")
  print(f"budget: ${args.budget_usd:.2f}")
  if args.dry_run:
    print("dry run: no credentials required, no API calls")
    return 0

  creds = require_env()
  out_root.mkdir(parents=True, exist_ok=True)
  ledger: dict[str, Any] = {
      "budget_usd": args.budget_usd,
      "spent_usd": 0.0,
      "stopped_early": False,
      "models": {},
  }
  original_yaml = (entry / "submission.yaml").read_text(encoding="utf-8")
  spent = 0.0
  observed: list[float] = []

  try:
    for model in models:
      patch_submission(entry, model)
      model_rows = []
      for task_id in tasks:
        reserve = max(observed) if observed else args.reserve_usd
        if spent + reserve > args.budget_usd:
          print(
              f"stopping before {model} {task_id}: spent ${spent:.4f} plus"
              f" reserve ${reserve:.4f} would exceed ${args.budget_usd:.2f}"
          )
          ledger["stopped_early"] = True
          break
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = out_root / f"{model}-{task_id}-{stamp}"
        env = os.environ.copy()
        env["GOOGLE_API_KEY"] = creds["GOOGLE_API_KEY"]
        env["GEMINI_API_KEY"] = creds["GOOGLE_API_KEY"]
        env["HF_TOKEN"] = creds["HF_TOKEN"]
        env["JUDGE_MODEL"] = args.judge_model or model
        env["JUDGE_BASE_URL"] = (
            "https://generativelanguage.googleapis.com/v1beta/openai"
        )
        env["JUDGE_API_KEY"] = creds["GOOGLE_API_KEY"]
        result = run_one_task(kit, entry, task_id, run_dir, env, args.trials)
        rows = result.get("tasks") or []
        row = rows[0] if rows else {"id": task_id, "score": 0.0, "tokens": {}}
        cost = task_cost(model, row)
        spent += cost
        observed.append(cost)
        record = {
            "model": model,
            "task": task_id,
            "score": row.get("score"),
            "status": row.get("status"),
            "tokens": tokens_from_task(row),
            "cost_usd": round(cost, 6),
            "spent_usd": round(spent, 6),
            "run_dir": str(run_dir),
        }
        model_rows.append(record)
        print(
            f"{model} {task_id}: score={record['score']} cost=${cost:.4f}"
            f" spent=${spent:.4f}"
        )
        ledger["spent_usd"] = round(spent, 6)
        ledger["models"][model] = model_rows
        ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        if spent >= args.budget_usd:
          ledger["stopped_early"] = True
          print("budget exhausted after this task")
          break
      if ledger["stopped_early"]:
        break
  finally:
    restore_submission(entry, original_yaml)

  ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
  print(f"ledger: {ledger_path}")
  print(f"spent: ${spent:.4f} of ${args.budget_usd:.2f}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
