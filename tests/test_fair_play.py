from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = [
    ROOT / "serve.py",
    ROOT / "harness.py",
    ROOT / "taskbridge.py",
    *sorted((ROOT / "ple_agent").glob("*.py")),
]
DEV_TASK_IDS = [
    "data-hall-mep-routing",
    "wind-diaphragm-shear",
    "lv-cable-sizing",
    "roof-deck-design",
]


def test_runtime_does_not_read_artifacts_or_graders():
  banned = ("artifacts/", "open(", "grader.py", "reference_files")
  for path in RUNTIME:
    text = path.read_text(encoding="utf-8")
    for token in banned:
      assert token not in text, f"{path.name} contains {token}"


def test_runtime_does_not_branch_on_dev_task_ids():
  for path in RUNTIME:
    text = path.read_text(encoding="utf-8")
    for task_id in DEV_TASK_IDS:
      assert task_id not in text, f"{path.name} names {task_id}"


def test_runtime_does_not_import_dev_runner():
  for path in RUNTIME:
    text = path.read_text(encoding="utf-8")
    assert "dev.run_eval" not in text
    assert "GOOGLE_API_KEY" not in text
