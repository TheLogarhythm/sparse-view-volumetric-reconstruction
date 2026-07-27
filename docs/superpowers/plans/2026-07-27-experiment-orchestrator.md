# Experiment Orchestrator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a safe resumable command that reconstructs one manifest, renders held-out views, and evaluates metrics.

**Architecture:** `run_baseline.sh` forwards trailing Hydra overrides. `run_experiment.sh` invokes that launcher followed by the existing renderer and evaluator. The evaluator accepts an explicit worker override while keeping the resolved-config default.

**Tech Stack:** Bash, Python argparse, unittest, existing FTGSPP virtual environment.

## Global Constraints

- Preserve the manifest schema and existing `outputs/<scene>/views_<N>/run_<iterations>` convention.
- Default the orchestrated full flow to `train.num_workers=0`, `train.persistent_workers=false`, and `eval.num_workers=0`.
- Keep metric computation in float space by retaining the evaluator's direct model render.

---

### Task 1: Forward baseline overrides

**Files:** Modify `scripts/run_baseline.sh`; modify `tests/test_run_baseline.py`.

**Interfaces:** `scripts/run_baseline.sh MANIFEST [MODE] [HYDRA_OVERRIDE ...]` prints and executes every trailing override. `FTGSPP_DRY_RUN=1` prints the command then exits before `uv` runs.

- [ ] **Step 1: Write the failing test**

```python
def test_dry_run_does_not_invoke_baseline(self) -> None:
    result = subprocess.run(
        [str(LAUNCHER), str(EXPERIMENT), "check", "eval.num_workers=0"],
        cwd=PROJECT_ROOT, env={**os.environ, "FTGSPP_DRY_RUN": "1"},
        text=True, capture_output=True, check=False,
    )
    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
    self.assertIn("eval.num_workers=0", result.stdout)
    self.assertNotIn("run_path=", result.stdout)
```

- [ ] **Step 2: Run test to verify it fails**

Run `python -m unittest tests/test_run_baseline.py -v`; expect a failure because dry-run is absent.

- [ ] **Step 3: Write minimal implementation**

```bash
EXTRA_OVERRIDES=("${@:3}")
COMMAND=( ... "pipeline=$PIPELINE" "${EXTRA_OVERRIDES[@]}" )
if [[ "${FTGSPP_DRY_RUN:-0}" == "1" ]]; then
  printf 'command:'; printf ' %q' "${COMMAND[@]}"; printf '\n'
  exit 0
fi
```

- [ ] **Step 4: Run test to verify it passes**

Run `python -m unittest tests/test_run_baseline.py -v`; expect PASS.

- [ ] **Step 5: Commit**

Run `git add scripts/run_baseline.sh tests/test_run_baseline.py && git commit -m "fix: forward baseline hydra overrides"`.

### Task 2: Add evaluator worker override

**Files:** Modify `scripts/evaluate.py`; create `tests/test_evaluate_cli.py`.

**Interfaces:** `scripts/evaluate.py --experiment PATH --run-path PATH [--num-workers N]`; when present, the supplied integer is passed to `make_mvdataset_eval_loader`.

- [ ] **Step 1: Write the failing test**

```python
def test_accepts_num_workers_override(self) -> None:
    module = load_evaluate_module()
    args = module.make_parser().parse_args([
        "--experiment", "experiment.json", "--run-path", "run", "--num-workers", "0",
    ])
    self.assertEqual(args.num_workers, 0)
```

- [ ] **Step 2: Run test to verify it fails**

Run `python -m unittest tests/test_evaluate_cli.py -v`; expect failure because parser support is absent.

- [ ] **Step 3: Write minimal implementation**

```python
def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    # existing arguments
    parser.add_argument("--num-workers", type=int)
    return parser

num_workers = config.eval.num_workers if args.num_workers is None else args.num_workers
```

- [ ] **Step 4: Run test to verify it passes**

Run `python -m unittest tests/test_evaluate_cli.py -v`; expect PASS.

- [ ] **Step 5: Commit**

Run `git add scripts/evaluate.py tests/test_evaluate_cli.py && git commit -m "feat: allow evaluator worker override"`.

### Task 3: Add orchestration command

**Files:** Create `scripts/run_experiment.sh`; create `tests/test_run_experiment.py`; modify `README.md`.

**Interfaces:** `scripts/run_experiment.sh MANIFEST [full|check] [--frame-interval N] [--num-workers N] [--overwrite-render]`. Full mode calls baseline, verifies `gaussians.pt` is non-empty, renders `test_render`, then runs metrics. Check mode stops after preflight.

- [ ] **Step 1: Write the failing tests**

```python
def test_full_dry_run_passes_safe_overrides_to_all_stages(self) -> None:
    result = run_orchestrator("full", "--frame-interval", "1", "--num-workers", "0")
    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
    self.assertIn("train.num_workers=0", result.stdout)
    self.assertIn("--num-workers 0", result.stdout)

def test_unknown_option_fails(self) -> None:
    result = run_orchestrator("full", "--unknown")
    self.assertNotEqual(result.returncode, 0)
    self.assertIn("unknown option", result.stderr)
```

- [ ] **Step 2: Run tests to verify they fail**

Run `python -m unittest tests/test_run_experiment.py -v`; expect failure because the script is missing.

- [ ] **Step 3: Write minimal implementation**

```bash
"$PROJECT_ROOT/scripts/run_baseline.sh" "$MANIFEST" "$MODE" \
  "train.num_workers=$NUM_WORKERS" "train.persistent_workers=false" \
  "eval.num_workers=$NUM_WORKERS"
[[ "$MODE" == check ]] && exit 0
[[ -s "$RUN_PATH/gaussians.pt" ]] || { echo "missing trained checkpoint" >&2; exit 1; }
"$PYTHON" "$RENDERER" "$RUN_PATH" "$RUN_PATH/test_render" --frame-interval "$FRAME_INTERVAL" --num-workers "$NUM_WORKERS"
"$PYTHON" "$EVALUATOR" --experiment "$MANIFEST" --run-path "$RUN_PATH" --frame-interval "$FRAME_INTERVAL" --num-workers "$NUM_WORKERS"
```

- [ ] **Step 4: Run tests to verify they pass**

Run `python -m unittest tests/test_run_experiment.py tests/test_run_baseline.py tests/test_evaluate_cli.py -v`; expect PASS.

- [ ] **Step 5: Document and commit**

Update README examples, then run `git add scripts/run_experiment.sh README.md tests/test_run_experiment.py && git commit -m "feat: orchestrate reconstruction rendering and metrics"`.

### Task 4: Verify the complete change

**Files:** Verify `scripts/run_baseline.sh`, `scripts/run_experiment.sh`, `scripts/evaluate.py`, and `tests/`.

- [ ] **Step 1: Check shell syntax**

Run `bash -n scripts/run_baseline.sh scripts/run_experiment.sh`; expect exit 0.

- [ ] **Step 2: Run the full unit suite**

Run `python -m unittest discover -s tests -v`; expect PASS without importing CUDA-dependent modules.

- [ ] **Step 3: Review the final diff**

Run `git diff --check HEAD~3..HEAD && git status --short`; expect no whitespace errors and only user-owned unrelated files remaining.
