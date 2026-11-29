"""Run the shared combined-metric analysis on saved checkpoint comparisons."""

import json

from grpo_mosp import eval_baselines
from grpo_mosp.experiment_moo_rewards import combined_metrics_post_hoc_eval as combined


def run_post_hoc(config, output, suite, tasks):
    agents = list(config["models"])
    sources = {
        name: output / name for name in (
            "suite/suite.jsonl", "suite/suite_manifest.json", "suite/transcripts.jsonl",
            "completed.json", "evaluation_manifest.json",
        )
    }
    task_sources = {agent: f"models/{agent}/tasks.jsonl" for agent in agents}
    sources.update({name: output / name for name in task_sources.values()})
    hashes = {name: combined.file_hash(path) for name, path in sources.items()}
    manifest = json.loads(sources["suite/suite_manifest.json"].read_text())
    evaluation = json.loads(sources["evaluation_manifest.json"].read_text())
    completed = json.loads(sources["completed.json"].read_text())
    if (hashes["suite/suite.jsonl"] != manifest["suite_id"]
            or hashes["suite/transcripts.jsonl"] != manifest["transcripts_id"]
            or evaluation["suite_id"] != manifest["suite_id"]
            or evaluation["config_id"] != manifest["config_id"]
            or eval_baselines.digest(config) != manifest["config_id"]):
        raise ValueError("Post hoc inputs differ from the frozen MOSP suite")
    if (len(tasks) != completed["tasks"] or set(completed["files"]) != set(agents)
            or set(evaluation["checkpoints"]) != set(agents)
            or any(hashes[name] != completed["files"][agent] for agent, name in task_sources.items())
            or any(task["checkpoint_id"] != evaluation["checkpoints"][task["model_id"]]["checkpoint_id"]
                   for task in tasks)):
        raise ValueError("Post hoc tasks differ from the completed checkpoint evaluation")
    graphs = {row["graph_id"]: row for row in suite}
    modes = list(dict.fromkeys(task["mode"] for task in tasks))
    return combined.run_analysis(
        output, output / "combined_metrics_post_hoc_eval",
        ({"modes": modes}, agents, dict(zip(agents, agents)), graphs, tasks, sources, hashes),
        include_setting_tables=True,
    )
