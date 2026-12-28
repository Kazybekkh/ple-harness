"""WebSocket server started by submission.yaml for each task.

The evaluator connects to 0.0.0.0:$PORT, sends one task, and executes the
requests this process sends back. The agent loop lives in harness.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import taskbridge
from harness import solve


if __name__ == "__main__":
  taskbridge.run(solve)
