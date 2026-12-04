#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cage_python="${CAGE_PYTHON:-$HOME/miniconda/envs/vllm/bin/python}"
if [[ ! -x "$cage_python" && -z "${CAGE_PYTHON:-}" ]]; then
    cage_python=python3
fi
cd -- "$repo_root"
exec "$cage_python" -B -m grpo_mosp.experiment_cage.experiment_cage "$@"
