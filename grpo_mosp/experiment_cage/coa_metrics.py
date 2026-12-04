"""Adapt the graph COA metrics to saved Blue defense rollouts."""

from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus

from grpo_mosp.figures import pyplot, save, write_csv
from grpo_mosp.reporting import table

from .cage import OfficialCage, Task, blue_actions
from .diversity import action_key
from .metrics import COST_FIELDS, load_attempts, load_run, reward_costs


METRICS = (
    ("validity_fraction", "Distinct valid COA fraction"),
    ("igd_plus_score", "IGD+ score"),
    ("hypervolume_ratio", "Hypervolume ratio"),
    ("min_jaccard_distance", "Minimum Jaccard distance"),
    ("observed_pareto_fraction", "Observed Pareto fraction"),
    ("combined_score", "Combined score"),
)
REFERENCE_POINT = [1.1] * len(COST_FIELDS)


def replay_costs(simulator, task, trace):
    env = simulator.start(Task(**task))
    totals = []
    for expected in trace:
        action_id = expected["action_id"]
        if blue_actions(env)[action_id] != expected:
            raise ValueError(f"Saved action mapping changed for {task['task_id']}")
        env.step(action_id)
        totals.append(reward_costs(env))
    return tuple(map(math.fsum, zip(*totals, strict=True)))


def observed_reference(objectives):
    points = np.unique(np.asarray(objectives, dtype=float), axis=0)
    lower = points.min(axis=0)
    span = np.ptp(points, axis=0)
    scale = np.where(span == 0, 1.0, span)
    keep = [
        not np.any(np.all(points <= point, axis=1) & np.any(points < point, axis=1))
        for point in points
    ]
    return points[keep], lower, scale


def score_coas(coas, front, lower, scale, k, minimum_jaccard):
    traces = [trace for trace, _ in coas]
    unique = dict(coas)
    for trace, costs in coas:
        if unique[trace] != costs:
            raise ValueError("Identical COAs have inconsistent costs on the same seeded task")
    points = np.array(list(unique.values()))
    normalized = (points - lower) / scale
    front_norm = (front - lower) / scale
    distance = float(IGDPlus(front_norm)(normalized))
    indicator = HV(ref_point=np.asarray(REFERENCE_POINT))
    volume = float(indicator(normalized))
    validity = len(unique) / k
    igd_score = float(np.clip(1.0 - distance / np.sqrt(len(COST_FIELDS)), 0, 1))
    volume_ratio = float(np.clip(volume / indicator(front_norm), 0, 1))
    diversity = minimum_jaccard(traces)
    front_members = {tuple(point) for point in front}
    return dict(
        validity_fraction=validity, igd_plus_score=igd_score, hypervolume_ratio=volume_ratio,
        min_jaccard_distance=diversity, observed_pareto_fraction=sum(cost in front_members for cost in unique.values()) / k,
        combined_score=validity * (1 + igd_score + volume_ratio + diversity),
        igd_plus_distance=distance, hypervolume=volume,
    )


def plot_summary(rows, output):
    plt = pyplot()
    figure, axes = plt.subplots(2, 3, figsize=(13, max(5, 2.1 + len(rows) * .60)), sharey=True)
    labels = [f"{row['model']} / {row['effort']} / {row['strategy']}" for row in rows]
    for ax, (metric, heading) in zip(axes.flat, METRICS, strict=True):
        ax.barh(range(len(rows)), [row[metric] for row in rows], color="#2b6f81")
        ax.set(title=heading, yticks=range(len(rows)), yticklabels=labels)
        ax.set_xlim(0, 4 if metric == "combined_score" else 1)
    axes[0, 0].invert_yaxis()
    figure.tight_layout()
    save(figure, output, "coa_comparison", plt)


def analyze(run, output, checkout, *, no_plots, minimum_jaccard):
    config, tasks, conditions = load_run(run)
    k = config["cli"]["--k"]
    output = output or run / "cage_metrics" / "coa"
    simulator = None
    by_task, objective_rows = defaultdict(list), []
    for condition, path in conditions:
        for task_id, episodes in load_attempts(path, tasks, k).items():
            task = tasks[task_id]
            coas = []
            for episode in episodes:
                trace = episode["ordered_trace"]
                saved = episode.get("reward_costs")
                if saved is None:
                    if simulator is None:
                        location = checkout or Path(config["cli"]["--cage-checkout"])
                        simulator = OfficialCage(location, Path(__file__).resolve().parent / ".deps")
                    costs = replay_costs(simulator, task, trace)
                else:
                    costs = tuple(float(saved[field]) for field in COST_FIELDS)
                if not math.isclose(-math.fsum(costs), episode["episode_return"], abs_tol=1e-8):
                    raise ValueError(f"Reward components disagree with the saved episode return for {task_id}")
                # Official costs are in tenths. Canonicalize floating-point ties before finding the front.
                costs = tuple(round(value, 1) for value in costs)
                coas.append((tuple(map(action_key, trace)), costs))
                objective_rows.append(dict(**condition, task_id=task_id, attempt=episode["attempt"],
                                           episode_return=episode["episode_return"],
                                           **dict(zip(COST_FIELDS, costs, strict=True))))
            by_task[task_id].append((condition, coas))

    task_rows, condition_rows, reference = [], defaultdict(list), {}
    for task_id, entries in by_task.items():
        front, lower, scale = observed_reference([cost for _, coas in entries for _, cost in coas])
        reference[task_id] = dict(front=front.tolist(), lower=lower.tolist(), scale=scale.tolist())
        for condition, coas in entries:
            row = dict(**condition, task_id=task_id, opponent=tasks[task_id]["opponent"],
                       horizon=tasks[task_id]["horizon"], **score_coas(coas, front, lower, scale, k, minimum_jaccard))
            task_rows.append(row)
            condition_rows[tuple(condition.values())].append(row)
    summary = []
    for condition, _ in conditions:
        rows = condition_rows[tuple(condition.values())]
        summary.append(dict(**condition, tasks=len(rows),
                            **{metric: mean(row[metric] for row in rows) for metric, _ in METRICS}))
    print("Custom CAGE COA metrics use a pooled observed reference front per task.")
    table("Custom COA metrics averaged over tasks",
          ["Model", "Effort", "Strategy", "Tasks", "Validity", "IGD+", "HV ratio", "Min Jaccard", "Pareto", "Combined"],
          [[r["model"], r["effort"], r["strategy"], r["tasks"], *[f"{r[m]:.3f}" for m, _ in METRICS]]
           for r in summary])
    write_csv(output / "metric_summary.csv", summary, list(summary[0]))
    write_csv(output / "task_metrics.csv", task_rows, list(task_rows[0]))
    write_csv(output / "objectives_per_coa.csv", objective_rows, list(objective_rows[0]))
    manifest = dict(objectives=COST_FIELDS, reference_point=REFERENCE_POINT, tasks=reference,
                    validity="Unique complete Blue action-and-host sequences / k",
                    jaccard="Directed transitions between successive (action, host) pairs",
                    pareto="Unique COAs on the pooled observed per-task cost front / k",
                    combined="V * (1 + IGD+ score + HV ratio + minimum Jaccard distance)")
    (output / "normalization.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if not no_plots:
        plot_summary(summary, output)
