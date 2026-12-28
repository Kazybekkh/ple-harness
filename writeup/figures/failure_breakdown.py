#!/usr/bin/env python3
"""Bar chart of per-task dev scores from a real ledger. No invented numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--ledger",
      default=str(Path(__file__).resolve().parents[2] / "runs" / "dev-eval" / "ledger.json"),
  )
  parser.add_argument("--model", default="")
  parser.add_argument(
      "--out",
      default=str(Path(__file__).resolve().parent / "failure_breakdown.png"),
  )
  args = parser.parse_args()
  path = Path(args.ledger)
  if not path.is_file():
    raise SystemExit(
        f"no ledger at {path}. Run the budgeted eval first. This script does"
        " not invent failure counts."
    )
  ledger = json.loads(path.read_text(encoding="utf-8"))
  models = ledger.get("models") or {}
  if not models:
    raise SystemExit("ledger has no model rows")
  model = args.model or next(iter(models))
  rows = models.get(model) or []
  if not rows:
    raise SystemExit(f"no rows for model {model}")
  labels = [row["task"] for row in rows]
  scores = [float(row.get("score") or 0) for row in rows]
  fig, ax = plt.subplots(figsize=(12, 5.5))
  colors = ["#b23a48" if s <= 0 else "#2f6f4e" if s >= 0.8 else "#c47b17" for s in scores]
  ax.bar(range(len(labels)), scores, color=colors)
  ax.set_xticks(range(len(labels)))
  ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=8)
  ax.set_ylim(0, 1)
  ax.set_ylabel("Score")
  ax.set_title(f"Dev-task scores for {model}")
  fig.tight_layout()
  out = Path(args.out)
  fig.savefig(out, dpi=160)
  plt.close(fig)
  print(out)


if __name__ == "__main__":
  main()
