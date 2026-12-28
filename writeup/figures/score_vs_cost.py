#!/usr/bin/env python3
"""Plot score versus cost from a real eval ledger. Refuses to invent numbers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_ledger(path: Path) -> dict:
  if not path.is_file():
    raise SystemExit(
        f"no ledger at {path}. Run the budgeted eval first. This script does"
        " not invent scores or costs."
    )
  return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--ledger",
      default=str(Path(__file__).resolve().parents[2] / "runs" / "dev-eval" / "ledger.json"),
  )
  parser.add_argument(
      "--out",
      default=str(Path(__file__).resolve().parent / "score_vs_cost.png"),
  )
  args = parser.parse_args()
  ledger = load_ledger(Path(args.ledger))
  models = ledger.get("models") or {}
  if not models:
    raise SystemExit("ledger has no model rows")

  fig, ax = plt.subplots(figsize=(8, 5.5))
  for model, rows in models.items():
    if not rows:
      continue
    xs, ys = [], []
    spent = 0.0
    scores = []
    for row in rows:
      spent += float(row.get("cost_usd") or 0)
      scores.append(float(row.get("score") or 0))
      xs.append(spent / len(scores))
      ys.append(sum(scores) / len(scores))
    ax.plot(xs, ys, marker="o", label=model)
  ax.set_xlabel("Mean cost per completed task (USD)")
  ax.set_ylabel("Mean score on completed tasks")
  ax.set_title("Dev score versus cost")
  ax.grid(True, alpha=0.3)
  ax.legend()
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)
  fig.tight_layout()
  fig.savefig(out, dpi=160)
  plt.close(fig)
  print(out)


if __name__ == "__main__":
  main()
