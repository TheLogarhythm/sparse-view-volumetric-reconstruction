# Method Environments

The repository-root `pyproject.toml` is deliberately a lightweight shared
tooling environment. It supports common experiment scripts, metrics-table
handling, visualisation, and tests; it must not become the environment for all
reconstruction methods.

Each reconstruction method owns its dependency definition under this directory:

```text
methods/<method-name>/
  README.md
  pyproject.toml and uv.lock       # when the method uses uv
  environment.yml                  # when the method requires Conda
  Dockerfile                       # when the method requires a container
```

Method-specific CUDA, PyTorch, custom-extension, checkpoint, and model
dependencies belong only in that method environment. Shared scripts should
invoke the relevant method interpreter or launcher rather than importing its
packages into the root environment.
