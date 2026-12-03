# MOO rewards with Inkling 2 Mini

The launcher defaults to Qwen. Select the pinned Unsloth NF4 Inkling 2 Mini checkpoint with `--model inkling-mini`. It uses the same constrained JSON policy and GRPO trainer with Inkling's native answer format and thinking disabled.

| `--lora` | Rank | Alpha | Inkling targets |
| --- | --- | --- | --- |
| `qwen` (default) | 8 | 16 | Attention in the last eight decoder layers, matching the historical Qwen adapter recipe |
| `unsloth` | 8 | 8 | Attention and routed expert projections in all decoder layers, matching the [Unsloth quick start](https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning#quick-start) |

Both presets use fresh adapters on the frozen Inkling base. Use a separate run for each preset. The saved launch and training configs record the choice.

## Inkling environment

From `graph_world/`, create an Inkling environment layered over the existing `grpo` runtime. The `--no-deps` install preserves its CUDA stack and allows Transformers 5.24 despite the upstream Unsloth package metadata cap.

```bash
conda activate grpo
python -m venv --system-site-packages models/.grpo-inkling
inkling_python="$PWD/models/.grpo-inkling/bin/python"
"$inkling_python" -m pip install --no-deps transformers==5.24.0 peft==0.22.0 \
  https://github.com/unslothai/unsloth/archive/ca81afef153225a0ca03ed976c80b8807e597dce.tar.gz \
  https://github.com/unslothai/unsloth-zoo/archive/fc41a2466be324eb86b866dd4d04b2f8960a5024.tar.gz
```

## Compare against the archived Qwen run

From `graph_world/`, run either preset with the archived Qwen launch profile and the exact training graphs, validation graphs, held-out graphs, and selection transcripts. The launcher checks file hashes and records their origin in the new run.

```bash
grpo_mosp/experiment_moo_rewards/experiment_moo_rewards.sh \
  --python "$inkling_python" --model inkling-mini --lora qwen \
  --reference-run grpo_mosp/full_runs/moo_rewards_run_20261113140643 \
  --dry-run
```

Replace `--lora qwen` with `--lora unsloth` for the documented Unsloth preset. Drop `--dry-run` to train and evaluate. Use `--mode prepare` to verify the copied inputs and write configs before downloading model weights. For an existing Inkling run, use `--output` with its run directory and the same Python interpreter.

Add `--rewards valid 'valid+hypervolume__weighted'` to run just those two conditions. Use `--help` to list all eight names. The evaluator includes the frozen model and reports changes against the corresponding validity baseline when that baseline is selected. The selection is saved with the run. Use a fresh run directory to change it.

## Run artifacts

New runs write to `grpo_mosp/experiment_moo_rewards/runs/YYYYMMDDHHMMSS/`. Each timestamped directory contains the graphs, configuration files, checkpoints, evaluation results, figures, logs, caches, and temporary files. Use `--runs-root` to choose another parent named `runs`, or `--output` to select a specific timestamped run for later stages. Archived runs in `full_runs/` can still supply `--reference-run` and can be selected explicitly for post-hoc scoring.

The launcher scores saved predictions automatically after evaluation in `--mode all` and `--mode eval`. `--no-plots` still writes the post-hoc scores and tables. From `graph_world/`, rescore a completed run with:

```bash
python -m grpo_mosp.experiment_moo_rewards.combined_metrics_post_hoc_eval \
  --run grpo_mosp/experiment_moo_rewards/runs/YYYYMMDDHHMMSS
```

Post-hoc scoring writes to `combined_metrics_post_hoc_eval/` inside the selected run. Without `--run`, it selects the newest completed run in the default `runs/` directory, falling back to the archived Qwen run. A custom `--output` must also be inside the selected run. Relative paths are resolved from that run directory.

Add `--compare-run <completed-reference-run>` to compare the frozen bases and matching reward conditions and seeds on the same held-out suite. The scorer checks that the graph inputs, evaluation settings, and training controls match. It uses shared normalization for the selected checkpoints and writes `paired_comparison.md` and `paired_comparison.csv` to a separate `combined_metrics_post_hoc_eval_vs_<reference-run>/` directory.
