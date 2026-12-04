"""Report CAGE COA quality and decision diversity."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from grpo_mosp.coa_metrics import minimum_jaccard
from grpo_mosp.experiment_cage.cage import OfficialCage, Task, blue_actions
from grpo_mosp.experiment_cage.diversity import action_key
from grpo_mosp.experiment_cage.metrics import (
    COST_FIELDS, OPERATIONAL_FIELDS, RESOURCE_FIELDS, load_attempts, load_run, operational_success, turn_costs,
)
from grpo_mosp.figures import pyplot, save, write_csv
from grpo_mosp.reporting import table


NEAR_DUPLICATE_THRESHOLD = 0.10
MAX_COSTS_PER_TURN = (4.8, 10.0, 1.0)  # In COST_FIELDS order.
METRICS = (
    ("mean_return", "Mean return"),
    ("best_return", "Best return (oracle)"),
    ("operational_down_turns", "Mean operational downtime turns"),
    ("operational_compromised_turns", "Mean privileged compromise turns"),
    ("restores", "Mean restores"),
    ("mean_pairwise_decision_distance", "Mean decision distance"),
    ("post_branch_decision_distance", "Decision distance after branch"),
    ("near_duplicate_percent", "Near-duplicate pairs (%)"),
    ("min_jaccard_distance", "Minimum Jaccard distance"),
    ("valid_coa_percent", "Valid COAs (%)"),
    ("hypervolume", "Raw hypervolume"),
)


def replay_outcome(simulator, task, trace):
    env = simulator.start(Task(**task))
    turns = []
    for expected in trace:
        action_id = expected["action_id"]
        if blue_actions(env)[action_id] != expected:
            raise ValueError(f"Saved action mapping changed for {task['task_id']}")
        env.step(action_id)
        turns.append(turn_costs(env))
    costs = {key: math.fsum(costs[key] for costs, _ in turns) for key in COST_FIELDS}
    operational = {key: sum(state[key] for _, state in turns) for key in OPERATIONAL_FIELDS}
    return costs, operational, operational_success(env)


def decision_key(action):
    family, host = action_key(action)
    if family in {"Sleep", "Monitor"}:
        return "passive", None
    if family.startswith("Decoy"):
        family = "decoy"
    return family, host


def pairwise_decision_distances(traces, start=0):
    return [
        sum(a != b for a, b in zip(left[start:], right[start:], strict=True)) / (len(left) - start)
        for left, right in combinations(traces, 2) if start < len(left)
    ]


def available_mean(values):
    observed = [value for value in values if value is not None]
    return mean(observed) if observed else None


def raw_hypervolume(costs, reference):
    """The volume of the box between a single minimizing point and its reference."""
    return math.prod(max(0.0, bound - cost) for cost, bound in zip(costs, reference, strict=True))


def score_task(episodes, horizon):
    returns = [episode["episode_return"] for episode in episodes]
    decisions = [tuple(map(decision_key, episode["ordered_trace"])) for episode in episodes]
    distances = pairwise_decision_distances(decisions)
    costs = {key: mean(episode[key] for episode in episodes) for key in COST_FIELDS}
    reference = tuple(horizon * limit for limit in MAX_COSTS_PER_TURN)
    branch_turn = episodes[0]["branch_turn"]
    suffix_distances = pairwise_decision_distances(decisions, branch_turn) if branch_turn is not None else []
    return dict(
        coas=len(episodes), mean_return=mean(returns), best_return=max(returns),
        **{f"mean_{key}_cost": value for key, value in costs.items()},
        **{f"reference_{key}_cost": value for key, value in zip(COST_FIELDS, reference, strict=True)},
        hypervolume=raw_hypervolume(costs.values(), reference),
        **{key: mean(episode[key] for episode in episodes) for key in OPERATIONAL_FIELDS},
        mean_pairwise_decision_distance=available_mean(distances),
        post_branch_decision_distance=available_mean(suffix_distances),
        near_duplicate_percent=100 * mean(d < NEAR_DUPLICATE_THRESHOLD for d in distances) if distances else None,
        min_jaccard_distance=minimum_jaccard([tuple(map(action_key, e["ordered_trace"])) for e in episodes]),
        valid_coa_percent=100 * mean(episode["success"] for episode in episodes),
    )


def plot_summary(rows, output):
    plt = pyplot()
    ncols = 3
    figure, axes = plt.subplots(math.ceil(len(METRICS) / ncols), ncols,
                               figsize=(14, 3.2 + len(rows) * 1.15), sharey=True)
    labels = [f"{row['model']} / {row['effort']} / {row['strategy']}" for row in rows]
    for ax, (metric, heading) in zip(axes.flat, METRICS):
        observed = [(i, row[metric]) for i, row in enumerate(rows) if row[metric] is not None]
        ax.barh([i for i, _ in observed], [value for _, value in observed], color="#2b6f81")
        ax.set(title=heading, yticks=range(len(labels)), yticklabels=labels)
        if not observed:
            ax.text(.5, .5, "Unavailable", transform=ax.transAxes, ha="center", va="center")
    for ax in list(axes.flat)[len(METRICS):]:
        ax.set_visible(False)
    axes[0, 0].invert_yaxis()
    figure.tight_layout()
    save(figure, output, "coa_comparison", plt)


def summarize(condition, rows):
    return dict(**condition, tasks=len(rows),
                **{field: available_mean(row[field] for row in rows) for field, _ in METRICS})


def analyze(run, output=None, checkout=None, *, no_plots=False):
    config, tasks, conditions = load_run(run)
    k = config["cli"]["--k"]
    output = output or run / "cage_metrics" / "coa_cage"
    simulator = None
    task_rows, summary, by_cell, episode_rows = [], [], [], []
    for condition, path in conditions:
        cells = defaultdict(list)
        rows = []
        for task_id, episodes in load_attempts(path, tasks, k).items():
            task = tasks[task_id]
            outcomes = []
            for episode in episodes:
                trace = episode["ordered_trace"]
                costs, operational, success = (episode.get(key) for key in ("reward_costs", "operational", "success"))
                if costs is None or operational is None or success is None:
                    if simulator is None:
                        here = Path(__file__).resolve().parent
                        location = checkout or Path(config["cli"].get("--cage-checkout") or here / ".cyborg")
                        simulator = OfficialCage(location, here / ".deps")
                    costs, operational, success = replay_outcome(simulator, task, trace)
                if not math.isclose(-math.fsum(costs[key] for key in COST_FIELDS), episode["episode_return"],
                                    abs_tol=1e-8):
                    raise ValueError(f"Reward components disagree with the saved episode return for {task_id}")
                if type(success) is not bool:
                    raise ValueError(f"Expected a boolean success at the end of the COA for {task_id}")
                resources = {key: episode.get(key) for key in RESOURCE_FIELDS}
                if any(value is not None and (not math.isfinite(value) or value < 0) for value in resources.values()):
                    raise ValueError(f"Invalid generation resource costs for {task_id}")
                outcome = dict(
                    **condition, task_id=task_id, attempt=episode["attempt"], success=success,
                    episode_return=episode["episode_return"], branch_turn=episode.get("branch_turn"),
                    **{key: round(costs[key], 1) for key in COST_FIELDS}, **operational, **resources,
                    ordered_trace=trace,
                )
                outcomes.append(outcome)
            row = dict(
                **condition, task_id=task_id, opponent=task["opponent"], horizon=task["horizon"],
                **score_task(outcomes, task["horizon"]),
            )
            rows.append(row)
            cells[task["opponent"], task["horizon"]].append(row)
            episode_rows.extend({key: value for key, value in episode.items() if key != "ordered_trace"}
                                for episode in outcomes)
        task_rows.extend(rows)
        summary.append(summarize(condition, rows))
        by_cell.extend(summarize(dict(**condition, opponent=opponent, horizon=horizon), cell)
                       for (opponent, horizon), cell in sorted(cells.items()))

    table("CAGE COA metrics averaged over tasks",
          ["Model", "Effort", "Strategy", "Tasks", *[heading for _, heading in METRICS]],
          [[row["model"], row["effort"], row["strategy"], row["tasks"],
            *["—" if row[field] is None else f"{row[field]:.3f}" for field, _ in METRICS]] for row in summary])
    for filename, rows in (("metric_summary.csv", summary), ("metric_summary_by_cell.csv", by_cell),
                           ("task_metrics.csv", task_rows), ("objectives_per_coa.csv", episode_rows)):
        write_csv(output / filename, rows, list(rows[0]))
    manifest = dict(
        defensive_costs=COST_FIELDS,
        hypervolume_reference_per_turn=dict(zip(COST_FIELDS, MAX_COSTS_PER_TURN, strict=True)),
        hypervolume="Raw single-point minimization hypervolume. Average COA costs per model, setting, and task, "
                    "then score against the fixed per-turn bounds multiplied by the horizon.",
        generation_seconds="Wall time spent in model decisions including tokenization and inference requests",
        generation_tokens="Sum of API total tokens across reasoning and action requests, including prompt tokens",
        replayed_turns="No additional generation time or tokens charged for replayed turns",
        validity="Percentage of attempts ending with an available operational server and no privileged compromise on it",
        jaccard="Minimum pairwise Jaccard distance on directed transitions between successive (action, host) pairs",
        decision_distance="Fraction of aligned turns with different action families or targets, averaged over pairs",
        action_families="Sleep and Monitor share one family. All decoys share one family.",
        post_branch_distance="Decision distance after the forced branch action. Undefined without a pair or suffix.",
        near_duplicate_threshold=NEAR_DUPLICATE_THRESHOLD,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not no_plots:
        plot_summary(summary, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Completed CAGE experiment run")
    parser.add_argument("--output", type=Path, help="Output directory inside the run")
    parser.add_argument("--cage-checkout", type=Path, help="Official simulator checkout for replaying older runs")
    parser.add_argument("--no-plots", action="store_true")
    options = parser.parse_args()
    analyze(options.run.resolve(), options.output, options.cage_checkout, no_plots=options.no_plots)
