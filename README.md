# Kazybek Khairulla PLE harness

Agent harness for the Kaggle competition [Google Agent Harness on Physical-Engineering's Last Exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam).

This repository is the competition entry. The official kit stays outside the repo.

## Layout

```
submission.yaml    name, google-cloud/gemini-4-hydrogen, install and serve
serve.py           WebSocket server on 0.0.0.0:$PORT
harness.py         plan, work, verify, and repair loop
ple_agent/         model client, tools, MCP bridge, token budget
taskbridge.py      competition serve protocol (from the official kit)
LICENSE            Apache-2.0
dev/               mock model, mock evaluator, budgeted eval runner
tests/             protocol, smoke, budget, and fair-play tests
writeup/           Writeup outline and figure scripts
```

`artifacts/` is written only by `eval/run.py`. It is absent until a real dev-set run.

## Architecture

For each task the evaluator sends the instruction, workdir, limits, and any MCP servers. The harness:

1. Connects to task MCP servers when they exist.
2. Runs a read-only planner that lists deliverable paths, methods, and checks.
3. Runs a worker that writes deliverables early and improves them.
4. Runs an independent verifier and up to two repair rounds while time and tokens remain.
5. Wraps up before the deadline or the 100M token cap and sends `done`.

The model is called through the OpenAI-compatible endpoint injected as `MODEL_BASE_URL` / `OPENAI_BASE_URL`. Streaming keeps the egress proxy from closing idle connections. Context is compacted so cached re-reads stay under the token cap. Staff asked participants to plan as if cache reads and writes count toward that cap.

The runtime never reads graders, reference files, or `artifacts/`, and it does not branch on task ids.

## Chosen model

`submission.yaml` declares `google-cloud/gemini-4-hydrogen`.

Reasons:

- Hydrogen and Gemini 3.8 Flash are the two models confirmed for later development evals.
- On the public leaderboard, Hydrogen harnesses score above Flash harnesses at a similar list price.
- Hydrogen cached input is cheaper than Flash cached input in the locked price table.
- Stage 2 defaults Hydrogen to xhigh reasoning. This harness sends `REASONING_EFFORT=xhigh`.

A later two-model comparison can still change this choice. If it does, update `submission.yaml` and document the comparison in the Writeup.

## Local checks without credentials

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest matplotlib
.venv/bin/python -m pytest -q
.venv/bin/python dev/run_eval.py --dry-run --kit /path/to/ple
```

Kit checks that need no API key:

```bash
# from the official kit checkout, with this repo beside it or named explicitly
uv run python -m kit validate /path/to/ple-harness
```

Full `kit check` needs Docker. The Docker daemon and the kit builder image work here. A mock overlay is provided because no Gemini key is present here:

```bash
PLE_KIT=/path/to/ple .venv/bin/python dev/check_local.py --kit-check --cancel-test
```

## Budgeted development evals

These commands need `GOOGLE_API_KEY` and `HF_TOKEN` in the environment. They are not run in this build environment.

```bash
export PLE_KIT=/path/to/ple
export GOOGLE_API_KEY=...   # never commit this
export HF_TOKEN=...         # never commit this

# Plan only
python dev/run_eval.py --dry-run --kit "$PLE_KIT"

# Two-model comparison, $50 cap, stop before exceeding it
python dev/run_eval.py \
  --kit "$PLE_KIT" \
  --models gemini-4-hydrogen,gemini-3.8-flash \
  --budget-usd 50 \
  --trials 1

# One cheaper model, a few tasks
python dev/run_eval.py \
  --kit "$PLE_KIT" \
  --models gemini-3.8-flash \
  --tasks wind-diaphragm-shear,engineers-estimate-check \
  --budget-usd 10
```

The runner:

- uses the official kit `eval/run.py`
- reads credentials only from `GOOGLE_API_KEY` and `HF_TOKEN`
- maps `GOOGLE_API_KEY` to `GEMINI_API_KEY` for the kit's Gemini provider
- temporarily sets `model_api` to `gemini/<id>` for the local run, then restores `google-cloud/gemini-4-hydrogen`
- tracks input, cache, output, and thinking tokens
- prices usage with the locked competition table
- stops before starting a task that would exceed `--budget-usd`

Local judge calls default to the same Gemini model. Record that in the Writeup. The official judge is Claude Opus 5.5.

Install Harbor before a real eval:

```bash
uv tool install harbor==0.20.0 --with websockets
```

## Figures

```bash
python writeup/figures/architecture.py
python writeup/figures/score_vs_cost.py --ledger runs/dev-eval/ledger.json
python writeup/figures/failure_breakdown.py --ledger runs/dev-eval/ledger.json
```

The score and failure scripts exit if the ledger is missing. They do not invent numbers.

## Fair play

- No secrets or env files in git.
- No dev task files in git.
- No training or fine-tuning on the tasks.
- Runtime limits: 2 CPUs, 4 GB RAM, 6 hours, 100M tokens, model endpoint only.

## License

Apache-2.0. `taskbridge.py` is copied from the official kit and remains under that license.
