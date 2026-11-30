# Frozen and fine-tuned MOSP checkpoint comparison

The shell launcher activates the `grpo` Conda environment. The runner uses the
suite generator and constrained evaluator behind `run_mosp.py`. The examples
below use paths relative to the `graph_world` repository root.
CUDA is required for inference. The default checkpoints use the installed
`models/qwen-frozen` and `models/inkling-mini` snapshots when available.
Inkling needs a vLLM build with the Inkling 2 runtime, such as the one documented
in the [ARC experiment](../experiment_arc3/README.md). The launcher discovers
`models/.vllm-inkling/bin/python` or accepts `--vllm-python`.

```bash
grpo_mosp/experiment_mosp/run_mosp_experiment.sh --dry-run
grpo_mosp/experiment_mosp/run_mosp_experiment.sh --mode smoke
grpo_mosp/experiment_mosp/run_mosp_experiment.sh --phase pilot
```

The smoke stage runs one exploration and one shared-transcript task per
checkpoint. The pilot uses 50 graph families. Use its
`pilot_precision.csv` to choose the confirmatory sample size, then exclude its
suite when generating the new run.

```bash
grpo_mosp/experiment_mosp/run_mosp_experiment.sh \
  --pilot-suite "grpo_mosp/experiment_mosp/runs/<pilot-timestamp>/suite/suite.jsonl"
```

The confirmatory default uses 200 graph families. Both modes request three
Pareto-optimal paths (`--k 3`) and use five repetitions at the primary
budget `B=8k`. Selection uses the same random-explorer transcripts for every
checkpoint. The primary estimate is the in-distribution difference in Pareto
slot score, with paired 95% graph-family bootstrap intervals. Pass
`--budget-multipliers 2 8 16` to include secondary exploration budgets.
Increase `--graphs` to increase the number of families in each of the five
domains.

Pass `--subgraphs N` or `--subgraphs MIN MAX`, `--nodes-per-subgraph MIN MAX`,
and `--outdegree N` or `--outdegree MIN MAX` to configure the base graph
generator. Use `--n-objectives` to set the number of base edge cost types
(default three). The objective-count shift adds one extra cost type.

## Reasoning effort

Pass one or more efforts with `--reasoning-effort none low medium high xhigh`.
The default is `none`, which uses direct constrained JSON generation. Enabled
efforts generate a bounded reasoning trace before each constrained action. All
generated tokens count toward the default budgets of 1,024 tokens per action
and 32,768 per task. The context limit defaults to 65,536 tokens. Thinking can
use up to 512 tokens per action, with space reserved for the JSON output.
Previous actions stay in the task history.

When sweeping efforts, reports identify each condition as `model@effort`. The
reference uses its `none` condition when available, then its first supported
requested effort. Both built-in checkpoints accept all five values. Frozen
Qwen's chat template aliases `high` to `xhigh`. Incompatible settings are
listed in the run config and log. To declare supported levels for a custom
checkpoint with a compatible chat template, add a `reasoning_efforts` list to
its model descriptor.

## Additional checkpoints

Supply a JSON file mapping aliases to model descriptors. Attach a compatible
PEFT LoRA adapter to either built-in base, or point to a merged Qwen or Inkling
snapshot loadable by the selected vLLM build.

```json
{
  "qwen-grpo": {
    "base": "qwen-frozen",
    "adapter": "./qwen-adapter",
    "excluded_datasets": ["./qwen-training-graphs.jsonl"]
  },
  "inkling-lora": {
    "base": "inkling-mini",
    "adapter": "./inkling-adapter",
    "excluded_datasets": ["./inkling-training-graphs.jsonl"]
  },
  "inkling-merged": {
    "family": "inkling",
    "model": "./inkling-merged"
  }
}
```

Paths inside the file are relative to the file. Hugging Face model and adapter
IDs require their full immutable `revision` and `adapter_revision`,
respectively. List any graph-based training and validation datasets under
`excluded_datasets` or pass them to `--exclude-dataset` before preparing the
suite. The reference defaults to `qwen-frozen` if selected. Use `--reference
inkling-mini` to measure fine-tuned Inkling against its frozen base.

```bash
grpo_mosp/experiment_mosp/run_mosp_experiment.sh \
  --models-file /path/to/checkpoints.json \
  --model qwen-frozen inkling-mini qwen-grpo inkling-lora
```

## Run artifacts

By default, each invocation writes to `runs/YYYYMMDDHHMMSS/`. It contains the
frozen `suite/`, `models/<alias>/tasks.jsonl`, backend and checkpoint manifests,
logs, `comparison.md`, and `comparison.csv`. The CSV includes all-k success,
discovery ceiling, selection loss, token and latency measures, and failures.
Exploration and selection measurements use the same MOSP grammar with each
model's native tokenizer. Latency includes the inference runtime used by the
respective checkpoint.

Use `--mode prepare` to generate only the suite. Use `--mode eval --output
<run-directory>` to evaluate and summarize that saved configuration.
`--mode summarize --output <run-directory>` regenerates reports from completed
results.

Completed evaluations also run the combined-metrics post hoc analysis from the
saved submissions. The run's `log.txt` has a table with each model's metrics
for every mode, domain, difficulty, path count, and traversal budget.
The `combined_metrics_post_hoc_eval/` directory contains the same scores and
rankings, per-task data, reward correlations, and PNG and SVG figures as the
MOO reward experiment. Its `metric_summary_by_setting.csv` mirrors the
per-setting tables. Use `--mode summarize --output <run-directory>` to generate
these artifacts from a completed run without model inference.
