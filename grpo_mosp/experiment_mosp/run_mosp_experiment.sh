#!/usr/bin/env bash
set -euo pipefail

mosp_experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export MOSP_MODULE=grpo_mosp.experiment_mosp.experiment_mosp
exec "${mosp_experiment_dir}/../run_mosp.sh" "$@"
