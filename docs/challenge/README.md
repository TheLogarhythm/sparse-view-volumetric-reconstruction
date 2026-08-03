# Challenge Validation Protocol

## Objective

Improve the SIGGRAPH Asia 2026 VVC sparse-view challenge score while retaining
a defensible, reproducible local validation procedure.

## Local reference

Use `001_1_seq0` public validation as the initial development reference:

- baseline: official FTGSPP;
- frames: 0–299;
- scale: 0.5;
- training cameras: `12,15,28,29,47,51`;
- held-out cameras: `02,10,17,18,19,33,38,46`;
- metrics: PSNR, SSIM, LPIPS-Alex, computed per frame and averaged over 2,400
  held-out images.

The completed baseline reference is PSNR 22.276, SSIM 0.874, and LPIPS 0.158.

## Candidate discipline

Make one substantive hypothesis per candidate. Hold scene, frames, held-out
cameras, seed, evaluation implementation, and training budget fixed unless a
candidate explicitly studies one of them. A candidate manifest must state the
parent baseline, changed factors, and expected metric effect.

Run candidates in this order:

1. preflight with `scripts/run_baseline.sh ... check`;
2. reduced debugging run when code or data flow changed;
3. full local-validation run;
4. full-frame held-out rendering and evaluation;
5. metric/failure comparison against the reference; and
6. retain or revert based on the predeclared metric decision rule.

## Test-data policy

Public validation is for tuning. Public test cases do not expose the held-out
RGB images required for local quality evaluation. Keep test submissions and
their official scores in a separate submission log; do not tune repeatedly on
test feedback.

## Experiment record

For every candidate, add a manifest under `configs/challenge/` and a short
entry containing commit, command, runtime, outputs, metrics, and failure
analysis. Store large artifacts under ignored `outputs/` and `results/`.
