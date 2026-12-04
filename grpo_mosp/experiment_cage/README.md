# Frozen models on CAGE Challenge 2

From the repository root, use Python 3.12 and the existing Qwen and Inkling
vLLM environments. Install the simulator dependencies separately from the
model-serving environments.

```sh
cage_dir=grpo_mosp/experiment_cage
git clone https://github.com/cage-challenge/cage-challenge-2.git "$cage_dir/.cyborg"
git -C "$cage_dir/.cyborg" checkout --detach 26ce1c1253fa9e2e73f25e6a7f2da32860c11257
~/miniconda/envs/vllm/bin/python -m pip install --target "$cage_dir/.deps" -r "$cage_dir/requirements.txt"

grpo_mosp/experiment_cage/run_cage.sh --models qwen-frozen inkling-mini \
  --reasoning-efforts none --diversity-strategy branch --n-tasks 45 --seed 153 --k 3
```

The default checkpoint aliases resolve to the repository's frozen Qwen NF4
and Inkling NVFP4 snapshots. Use `ALIAS=PATH` for another local frozen Qwen
or Inkling base snapshot. Use `--vllm-python` and `--inkling-vllm-python`
to override the serving interpreters. By default the models run without
thinking. `--thinking-enabled` selects medium unless you supply explicit
reasoning efforts. The sampling flags apply to each selected model. You
can use separate invocations for different sampling settings.

The evaluator uses the official CAGE 2 v2.1 Scenario2 wrapper, simulator,
and rewards. It gives the language model the Blue observation in readable form
and the enumerated Blue action menu. The opponent and episode horizon stay
outside the prompt. vLLM constrains each output to one menu ID. The simulator
feeds the next observation back to the model. The run defines 1,000 episodes
for each opponent and horizon, for 9,000 tasks total. `--n-tasks` samples
uniformly without replacement. Episode seeds derive from `--benchmark-seed`
and the task ID, so models and COA attempts can start from the same seeded
episode. This task catalog uses independent episode seeds, while the historical
leaderboard seeded its evaluation run with 153.

`--k` defaults to three. The runner generates exactly k COAs per task and
strategy. `--diversity-strategy` takes one or more values. The runner evaluates
each model and reasoning effort on each selected strategy using the same task
sample.

| Strategy | Rollout behavior |
|---|---|
| `branch` (default) | Run the first COA and find the first Blue decision that sees an exploit alert or suspected user or privileged compromise. Replay the preceding Blue actions from the same simulator seed for each other COA, checking that the observations and rewards match. Each branch chooses from the official menu with previous branch choices excluded for that turn, then continues with the full menu. If an episode has no qualifying alert before a decision, branch from the opening decision. |
| `strategy` | Start fresh for each COA. Assign investigation-first, deception-first, and continuity-first priorities in that order, cycling through them if k is greater than three. |
| `summary` | Start fresh for each COA. After the first, summarize the preceding traces' actions, targets, and early decisions for the model and ask for a materially different approach. |

Each condition scores all k COAs, including any coincidentally identical traces.
The logs record duplicates, and the summary counts tasks with fewer than k
distinct traces. Branch rollouts share a prefix. The episode score includes
the full trajectory, including the replayed turns.

Each run writes to `runs/YYYYMMDDHHMMSS/` in UTC. `config.json` records the
CLI and benchmark settings, `tasks.json` captures the selected task manifest,
and `log.txt` records the settings, observations, model outputs, actions, and
rewards. Each `MODEL/EFFORT/STRATEGY/` directory has turn records in `turns.jsonl`,
all complete sampled traces in `attempts.jsonl`, distinct traces in
`coas.jsonl`, and scores in `summary.json`.

After evaluation, `cage_metrics/` contains a leaderboard-style comparison in
`challenge_totals.csv`, per-opponent and horizon statistics in
`episode_returns.csv`, and a pyplot figure in PNG and SVG. The same tables are
appended to `log.txt`. The report sums the nine cell means when all nine are
represented and identifies whether the sample used all 9,000 tasks. Confidence
intervals use a 95% normal approximation across task means, with a separate
variance estimate for each cell. Repeated COAs for the same task contribute to
its mean. Cells with fewer than two tasks have no confidence interval.

The runner invokes `coa_metrics_cage.py` and writes CSVs and figures under
`cage_metrics/coa_cage/`. Summary CSVs report aggregates per condition and
per opponent and horizon. Task and attempt CSVs retain individual results.

- Quality includes mean and best-of-k official return, operational downtime
  turns, privileged compromise turns on the operational server, and restores.
- Decision diversity includes mean pairwise distance over aligned turns and
  the percentage of pairs with less than 10% differing turns. Sleep and Monitor
  count as one action family, and all decoys count as another. Branch runs also
  report decision distance after the forced branch action. Pairwise results
  require at least two COAs and, for the branch statistic, a remaining turn.
- Minimum Jaccard and terminal validity retain their directed-transition and
  operational-server definitions.
- Raw hypervolume scores the mean defensive cost vector across the COAs of
  each model, setting, and task. For T turns, the common reference in
  compromise, disruption, and restoration order is `(4.8T, 10T, T)`. The
  task CSV records the mean costs and reference coordinates. Raw volume
  depends on the episode horizon, so use the by-horizon summary for comparisons.
- The attempt CSV records generation time and tokens for model calls. Replayed
  turns carry no additional generation cost.

To recompute reports from saved outputs, run
`grpo_mosp/experiment_cage/run_cage.sh --metrics-only PATH_TO_RUN`.
The launcher uses the local vLLM Python by default. Set `CAGE_PYTHON` to
override it. The analysis uses NumPy, NetworkX, matplotlib, and pymoo.
