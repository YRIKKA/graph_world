import csv
import json

import pytest

from grpo_mosp import eval_baselines
from grpo_mosp.experiment_mosp import experiment_mosp as experiment
from grpo_mosp.experiment_mosp.inference import CompletionBackend
from grpo_mosp.policy import ConstrainedPolicy


def test_presets_and_fine_tuned_descriptors(tmp_path):
    cli = experiment.parser()
    defaults = experiment.make_config(cli.parse_args([]), tmp_path)
    cells = list(experiment.task_cells(defaults))
    assert len(defaults["models"]) * defaults["graphs"] * len(cells) == 4000
    assert sum(cell[0] == experiment.SELECT for cell in cells) == 5
    assert {cell[1] for cell in cells} == {3}
    assert defaults["graph_generation"]["objectives"] == 3

    (tmp_path / "merged").mkdir()
    (tmp_path / "adapter").mkdir()
    training_data = tmp_path / "training.jsonl"
    training_data.touch()
    models_file = tmp_path / "models.json"
    models_file.write_text(json.dumps({
        "inkling-ft": {"model": "./merged", "family": "inkling"},
        "qwen-ft": {"base": "qwen-frozen", "adapter": "./adapter", "excluded_datasets": ["training.jsonl"]},
    }))
    args = cli.parse_args(["--models-file", str(models_file), "--model", "inkling-ft", "qwen-ft", "--phase", "pilot"])
    config = experiment.make_config(args, tmp_path)
    assert config["graphs"] == 50
    assert config["suite_seed"] != defaults["suite_seed"]
    assert config["models"]["inkling-ft"]["model"] == str(tmp_path / "merged")
    assert config["models"]["qwen-ft"]["adapter"] == str(tmp_path / "adapter")
    assert config["models"]["qwen-ft"]["model"] == defaults["models"]["qwen-frozen"]["model"]
    assert str(training_data) in config["excluded_datasets"]


def test_graph_flags_configure_suite_and_task_cells(tmp_path):
    args = experiment.parser().parse_args([
        "--subgraphs", "3", "--nodes-per-subgraph", "7", "10",
        "--outdegree", "2", "4", "--k", "4", "--n-objectives", "5", "--repetitions", "1",
    ])
    config = experiment.make_config(args, tmp_path)
    graph = config["graph_generation"]
    assert graph["subgraphs"] == [3, 3]
    assert graph["nodes_per_subgraph"] == [7, 10]
    assert graph["outdegree"] == [2, 4]
    assert graph["large_nodes_per_subgraph"] == [11, 14]
    assert graph["density_outdegree"] == [3, 5]
    assert graph["objectives"] == 5
    assert list(experiment.task_cells(config)) == [
        (experiment.EXPLORE, 4, 8, 0), (experiment.SELECT, 4, 8, 0),
    ]
    # Prepared suites saved before --k used three exploration values and one selection value.
    config["ks"] = [1, 2, 3]
    del config["selection_k"]
    assert list(experiment.task_cells(config))[-1] == (experiment.SELECT, 2, 8, 0)


def test_completion_backend_preserves_trie_and_limited_policy(monkeypatch):
    runtime = CompletionBackend("http://127.0.0.1", "inkling", "inkling", None)
    monkeypatch.setattr(runtime, "encode", lambda text, **kwargs: list(map(ord, text)))
    requests = []

    def request(path, **payload):
        requests.append((path, payload))
        if path == "/tokenize":
            return {"tokens": [1, 2]}
        token = payload["allowed_token_ids"][-1]
        return {"choices": [{"token_ids": [token], "logprobs": {"token_logprobs": [-0.1]}}]}

    monkeypatch.setattr(runtime, "request", request)
    policy = ConstrainedPolicy(None, runtime, context_limit=16, token_sampler=runtime.sample_token)
    bounded = eval_baselines.limited_policy(policy, dict(max_task_tokens=2, max_action_tokens=2))
    context = bounded.prompt([dict(role="user", content="Observe.")])
    result = bounded.sample(context, ["ax", "ay"])
    assert result.tokens == [ord("a"), ord("y")]
    assert requests[0][1]["chat_template_kwargs"] == {"reasoning_effort": "none"}
    assert requests[0][1]["continue_final_message"]
    assert requests[1][1]["prompt"] == [1, 2, ord("a")]
    assert requests[1][1]["allowed_token_ids"] == [ord("x"), ord("y")]
    assert bounded.generated == 2
    with pytest.raises(eval_baselines.EvaluationLimit, match="token_limit"):
        bounded.sample(context, ["ax", "ay"])


def test_summary_uses_paired_cells_and_reports_discovery(tmp_path, monkeypatch):
    args = experiment.parser().parse_args(["--phase", "pilot", "--bootstrap-samples", "10"])
    config = experiment.make_config(args, tmp_path)
    suite = [
        dict(graph_id=f"{domain}-{difficulty}", family_id=f"{domain}-{difficulty}",
             variant=0, domain=domain, difficulty=difficulty)
        for domain in eval_baselines.DOMAINS for difficulty in ("easy", "hard")
    ]
    monkeypatch.setattr(experiment, "read_suite", lambda *_args: (suite, {}))
    files = {}
    for name, score in (("qwen-frozen", 0.25), ("inkling-mini", 0.5)):
        model_dir = tmp_path / "models" / name
        model_dir.mkdir(parents=True)
        tasks = [
            dict(graph, model_id=name, mode=mode, k=k, B=k * multiplier, budget_multiplier=multiplier,
                 repetition=repetition, metrics=dict.fromkeys(eval_baselines.METRICS, score))
            for graph in suite for mode, k, multiplier, repetition in experiment.task_cells(config)
        ]
        path = model_dir / "tasks.jsonl"
        eval_baselines.jsonl(path, tasks)
        files[name] = eval_baselines.file_hash(path)
    eval_baselines.write_json(tmp_path / "completed.json", {"files": files})

    experiment.summarize(config, tmp_path)
    with (tmp_path / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    primary = [row for row in rows if row["primary"] == "True"]
    assert {row["metric"] for row in primary} == set(eval_baselines.METRICS)
    assert all(float(row["difference"]) == 0.25 for row in primary)
    assert (tmp_path / "pilot_precision.csv").is_file()


def test_post_hoc_tables_keep_budgets_and_models_separate(capsys):
    from grpo_mosp.experiment_moo_rewards import combined_metrics_post_hoc_eval as combined

    agents = ["inkling-mini", "qwen-frozen"]
    rows = [
        dict(mode=experiment.EXPLORE, k=3, B=budget, domain="in_distribution",
             difficulty=difficulty, family_id=difficulty, agent_id=agent,
             **{metric: score for metric, _ in combined.METRICS})
        for budget in (6, 24)
        for difficulty in ("easy", "hard")
        for agent, score in zip(agents, (budget / 24, 0.5))
    ]

    summary = combined.summarize_settings(rows, agents)
    overall = {(row["B"], row["agent_id"]): row["validity_fraction"]
               for row in summary if row["difficulty"] == "all"}
    assert overall == {
        (6, "inkling-mini"): 0.25, (24, "inkling-mini"): 1.0,
        (6, "qwen-frozen"): 0.5, (24, "qwen-frozen"): 0.5,
    }
    log = capsys.readouterr().out
    assert "k=3 | B=6" in log and "k=3 | B=24" in log
    assert "inkling-mini" in log and "qwen-frozen" in log
