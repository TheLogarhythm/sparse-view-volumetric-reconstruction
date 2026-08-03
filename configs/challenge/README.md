# Challenge Experiment Manifests

Create one JSON manifest per score-optimization candidate in this directory.
Start from the matching baseline manifest in `configs/experiments/`, preserve
the public-validation held-out camera set, and give the candidate an explicit
name in its `scene`/output convention.

Each candidate must document its parent baseline and one clear experimental
hypothesis in a neighboring Markdown file. Do not place data, checkpoints,
renders, tokens, or submission credentials here.

Until a target scene and challenge-permitted optimization hypothesis are chosen,
the existing `configs/experiments/001_1_seq0/views_6.json` is the local
reference manifest.
