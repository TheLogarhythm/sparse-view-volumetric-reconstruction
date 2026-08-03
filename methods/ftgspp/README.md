# FTGSPP Baseline Environment

FTGSPP is an official external baseline distributed with the restricted VVC
release. Its source and environment remain outside Git at:

```text
data/SiggraphAsia2026VVC/baseline_code/
data/SiggraphAsia2026VVC/baseline_code/.venv/
```

Install or validate it from that directory:

```bash
cd data/SiggraphAsia2026VVC/baseline_code
UV_CACHE_DIR=/tmp/ftgspp-uv-cache bash scripts/install_env.sh
```

FTGSPP requires Python 3.12, CUDA-enabled PyTorch, gsplat, RoMa, and compiled
CUDA extensions. Do not add those dependencies to the repository-root
`pyproject.toml`.

Project launchers call its interpreter explicitly, for example:

```bash
data/SiggraphAsia2026VVC/baseline_code/.venv/bin/python scripts/evaluate.py ...
```

If FTGSPP is changed locally for a challenge candidate, record the external
source revision and patch separately; do not commit the external baseline or
restricted data into this repository.
