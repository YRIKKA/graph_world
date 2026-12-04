"""Read CAGE rollouts and report the official episode-return metrics."""

import json
import math
from collections import defaultdict
from itertools import product
from statistics import NormalDist, mean, stdev

from grpo_mosp.figures import pyplot, save, write_csv
from grpo_mosp.reporting import table

from .cage import EPISODES_PER_CELL, HORIZONS, OPPONENTS

CELLS = tuple(product(HORIZONS, OPPONENTS))
Z95 = NormalDist().inv_cdf(0.975)
COST_FIELDS = ("compromise", "service_disruption", "restoration")
RESOURCE_FIELDS = ("generation_seconds", "generation_tokens")
OPERATIONAL_FIELDS = ("operational_down_turns", "operational_compromised_turns", "restores")


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def load_run(run):
    config = json.loads((run / "config.json").read_text())
    rows = json.loads((run / "tasks.json").read_text())
    tasks = {row["task_id"]: row for row in rows}
    if len(tasks) != len(rows) or not tasks:
        raise ValueError("Expected a nonempty CAGE manifest with unique task IDs")
    strategies = config["cli"].get("--diversity-strategy")
    conditions = []
    for model, effort, strategy in product(config["models"], config["reasoning_efforts"], strategies or ["legacy"]):
        path = run / model / effort
        if strategies:
            path /= strategy
        conditions.append((dict(model=model, effort=effort, strategy=strategy), path))
    return config, tasks, conditions


def load_attempts(path, tasks, k):
    groups = defaultdict(list)
    for episode in read_jsonl(path / "attempts.jsonl"):
        task = tasks.get(episode["task_id"])
        if task is None:
            raise ValueError(f"Unexpected task in {path}: {episode['task_id']}")
        if episode["attempt"] > k:
            continue  # Older retry-based runs scored only the first k attempts.
        if len(episode["ordered_trace"]) != task["horizon"] or not math.isfinite(episode["episode_return"]):
            raise ValueError(f"Incomplete or invalid episode in {path}: {episode['task_id']}")
        groups[episode["task_id"]].append(episode)
    expected = list(range(1, k + 1))
    if groups.keys() != tasks.keys() or any(sorted(e["attempt"] for e in group) != expected for group in groups.values()):
        raise ValueError(f"Missing or duplicated CAGE attempts in {path}")
    return groups


def reward_costs(env, breakdown=None):
    """Read the simulator's actual state penalties and executed action cost."""
    if breakdown is None:
        breakdown = env.get_reward_breakdown("Blue")
    return (
        -math.fsum(host.confidentiality for host in breakdown.values()),
        -math.fsum(host.availability for host in breakdown.values()),
        -float(env.get_last_action("Blue").cost),
    )


def turn_costs(env):
    breakdown = env.get_reward_breakdown("Blue")
    costs = dict(zip(COST_FIELDS, reward_costs(env, breakdown), strict=True))
    server = breakdown["Op_Server0"]
    operational = dict(
        operational_down_turns=int(server.availability < 0),
        operational_compromised_turns=int(server.confidentiality < 0),
        restores=int(costs["restoration"] > 0),
    )
    return costs, operational


def operational_success(env):
    server = env.get_reward_breakdown("Blue")["Op_Server0"]
    return server.confidentiality == 0 and server.availability == 0


def interval(center, se):
    if se is None:
        return None, None
    return center - Z95 * se, center + Z95 * se


def collect_metrics(run):
    config, tasks, conditions = load_run(run)
    k = config["cli"]["--k"]
    cells, totals = [], []
    for condition, path in conditions:
        grouped = defaultdict(list)
        for task_id, episodes in load_attempts(path, tasks, k).items():
            task = tasks[task_id]
            grouped[task["horizon"], task["opponent"]].append([e["episode_return"] for e in episodes])
        condition_cells = []
        for horizon, opponent in CELLS:
            groups = grouped[horizon, opponent]
            returns = [value for group in groups for value in group]
            task_means = [mean(group) for group in groups]
            center = mean(task_means) if groups else None
            se = stdev(task_means) / math.sqrt(len(groups)) if len(groups) > 1 else None
            low, high = interval(center, se)
            condition_cells.append(dict(**condition, horizon=horizon, opponent=opponent, tasks=len(groups),
                                        episodes=len(returns), mean_return=center,
                                        episode_sd=stdev(returns) if len(returns) > 1 else None,
                                        task_mean_se=se, ci95_low=low, ci95_high=high))
        cells.extend(condition_cells)
        covered = [row for row in condition_cells if row["tasks"]]
        nine_cell_total = math.fsum(row["mean_return"] for row in covered) if len(covered) == len(CELLS) else None
        full = all(row["tasks"] == EPISODES_PER_CELL for row in condition_cells)
        se = (math.sqrt(math.fsum(row["task_mean_se"] ** 2 for row in covered))
              if nine_cell_total is not None and all(row["task_mean_se"] is not None for row in covered) else None)
        low, high = interval(nine_cell_total, se)
        cell_means = {f"{row['opponent']}_{row['horizon']}": row["mean_return"] for row in condition_cells}
        totals.append(dict(**condition, tasks=len(tasks), episodes=len(tasks) * k, covered_cells=len(covered),
                           full_suite=full, **cell_means, nine_cell_total=nine_cell_total,
                           ci95_low=low, ci95_high=high))
    return cells, totals


def number(value):
    return "—" if value is None else f"{value:.3f}"


def format_interval(row):
    if row["ci95_low"] is None:
        return "—"
    return f"[{number(row['ci95_low'])}, {number(row['ci95_high'])}]"


def plot_returns(cells, totals, output):
    plt = pyplot()
    figure, axes = plt.subplots(1, len(HORIZONS), figsize=(13, max(3, len(totals) * .34 + 1.7)), sharey=True)
    labels = [f"{row['model']} / {row['effort']} / {row['strategy']}" for row in totals]
    for ax, horizon in zip(axes, HORIZONS, strict=True):
        for index, opponent in enumerate(OPPONENTS):
            rows = [row for row in cells if row["horizon"] == horizon and row["opponent"] == opponent]
            observed = [(i, row) for i, row in enumerate(rows) if row["tasks"]]
            ax.errorbar([row["mean_return"] for _, row in observed],
                        [i + (index - 1) * .22 for i, _ in observed],
                        xerr=[Z95 * (row["task_mean_se"] or 0) for _, row in observed],
                        fmt="o", capsize=2, label=opponent)
        ax.set(title=f"{horizon} turns", xlabel="Mean Blue episode return", yticks=range(len(labels)),
               yticklabels=labels)
        ax.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    axes[-1].legend(loc="best")
    figure.tight_layout()
    save(figure, output, "episode_returns", plt)


def report(run, *, no_plots=False):
    cells, totals = collect_metrics(run)
    output = run / "cage_metrics"
    write_csv(output / "episode_returns.csv", cells, list(cells[0]))
    write_csv(output / "challenge_totals.csv", totals, list(totals[0]))
    print("CAGE 2 v2.1. Confidence intervals use a normal approximation across task means.")
    print("All k returns contribute to each task mean. Empty cells and intervals remain blank in the CSV.")
    table("CAGE returns by horizon and opponent",
          ["Model", "Effort", "Strategy", "Turns", "Opponent", "Tasks", "Episodes", "Mean", "SD", "95% CI"],
          [[r["model"], r["effort"], r["strategy"], r["horizon"], r["opponent"], r["tasks"], r["episodes"],
            number(r["mean_return"]), number(r["episode_sd"]), format_interval(r)] for r in cells])
    table("CAGE nine-cell totals",
          ["Model", "Effort", "Strategy", "Cells", "Full suite",
           *[f"{opponent} {horizon}" for horizon, opponent in CELLS], "Total", "95% CI"],
          [[r["model"], r["effort"], r["strategy"], f"{r['covered_cells']}/{len(CELLS)}",
            "yes" if r["full_suite"] else "no",
            *[number(r[f"{opponent}_{horizon}"]) for horizon, opponent in CELLS],
            number(r["nine_cell_total"]), format_interval(r)] for r in totals])
    if not no_plots:
        plot_returns(cells, totals, output)
