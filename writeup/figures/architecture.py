#!/usr/bin/env python3
"""Draw the harness architecture diagram for the Writeup."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


BOXES = [
    (0.05, 0.62, 0.25, 0.22, "Evaluator\nWebSocket task"),
    (0.38, 0.62, 0.25, 0.22, "serve.py\nharness.py"),
    (0.71, 0.62, 0.24, 0.22, "Declared model\nvia egress proxy"),
    (0.38, 0.28, 0.25, 0.22, "Task container\nbash, files, MCP"),
    (0.05, 0.28, 0.25, 0.22, "Planner\nread-only survey"),
    (0.71, 0.28, 0.24, 0.22, "Worker and verifier\nwrite, check, repair"),
]


def draw(path: Path) -> None:
  fig, ax = plt.subplots(figsize=(11, 6.2))
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")
  ax.set_title("PLE harness: plan, work, verify", fontsize=14, pad=12)
  for x, y, w, h, label in BOXES:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor="#eef3f8",
            edgecolor="#1f3b57",
            linewidth=1.4,
        )
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10)
  arrows = [
      ((0.30, 0.73), (0.38, 0.73)),
      ((0.63, 0.73), (0.71, 0.73)),
      ((0.50, 0.62), (0.50, 0.50)),
      ((0.30, 0.39), (0.38, 0.39)),
      ((0.63, 0.39), (0.71, 0.39)),
  ]
  for (x1, y1), (x2, y2) in arrows:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->", "color": "#1f3b57", "lw": 1.4},
    )
  ax.text(
      0.5,
      0.08,
      "The runtime harness talks only to the evaluator protocol and the declared model.",
      ha="center",
      fontsize=9,
  )
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.tight_layout()
  fig.savefig(path, dpi=160)
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--out",
      default=str(Path(__file__).resolve().parent / "architecture.png"),
  )
  args = parser.parse_args()
  draw(Path(args.out))
  print(args.out)


if __name__ == "__main__":
  main()
