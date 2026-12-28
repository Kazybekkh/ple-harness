import json
from pathlib import Path

from dev.run_eval import tokens_from_task, task_cost, load_dev_tasks, find_kit


def test_tokens_from_kit_row():
  row = {"tokens": {"input": 1000, "cache": 800, "output": 50}}
  counts = tokens_from_task(row)
  assert counts["input_tokens"] == 1000
  assert counts["cache_read_tokens"] == 800
  cost = task_cost("gemini-3.8-flash", row)
  # uncached 200 * 1.50 + cache 800 * 0.15 + output 50 * 7.50, per million
  expected = (200 * 1.50 + 800 * 0.15 + 50 * 7.50) / 1_000_000
  assert abs(cost - expected) < 1e-12


def test_kit_dev_set_lists_29_tasks():
  kit = find_kit(None)
  ids = load_dev_tasks(kit)
  assert len(ids) == 29
  assert "wind-diaphragm-shear" in ids


def test_dry_run_needs_no_credentials(monkeypatch):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("HF_TOKEN", raising=False)
  from dev import run_eval
  import sys

  argv = sys.argv
  sys.argv = ["run_eval.py", "--dry-run", "--kit", str(find_kit(None))]
  try:
    assert run_eval.main() == 0
  finally:
    sys.argv = argv
