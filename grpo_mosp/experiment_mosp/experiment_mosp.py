"""Compare frozen and fine-tuned checkpoints on one held-out MOSP suite."""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from grpo_mosp import run_mosp
from grpo_mosp.model_backends import validate_revision
from grpo_mosp.run_artifacts import RUN_TIMEZONE, TIMESTAMP_FORMAT, artifact_environment

from grpo_mosp.experiment_mosp.inference import EFFORTS, load_policy, supported_efforts

HERE = Path(__file__).resolve().parent
ROOT = run_mosp.ROOT
QWEN = "qwen-frozen"
INKLING = "inkling-mini"
INKLING_MODEL = "thinkingmachines/Inkling-2-Mini"
INKLING_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
EXPLORE = "independent_exploration"
SELECT = "shared_transcript_selection"
GRAPH_FIELDS = ("graph_id", "family_id", "variant", "domain", "difficulty")
TOKEN_BUDGETS = dict(context_limit=65_536, max_action_tokens=1_024, max_task_tokens=32_768)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("all", "prepare", "eval", "summarize", "smoke"), default="all")
    result.add_argument("--phase", choices=("pilot", "confirmatory"), default="confirmatory")
    result.add_argument("--output", type=run_mosp.resolve_path, help="Run directory. Required for eval and summarize.")
    result.add_argument("--model", nargs="+", help="Checkpoint aliases. Defaults to qwen-frozen inkling-mini.")
    result.add_argument("--reasoning-effort", nargs="+", choices=EFFORTS, default=["none"],
                        help="Evaluate each compatible effort for every model [default: none]")
    result.add_argument("--models-file", type=run_mosp.resolve_path, help="JSON mapping additional aliases to checkpoints.")
    result.add_argument("--reference", help="Comparison reference. Defaults to qwen-frozen when selected.")
    result.add_argument("--graphs", type=int, help="Total graph families, a multiple of ten. Defaults to 50 pilot or 200 confirmatory.")
    result.add_argument("--subgraphs", nargs="+", type=int, metavar="N",
                        help="Fixed subgraph count N or inclusive MIN MAX")
    result.add_argument("--nodes-per-subgraph", nargs=2, type=int, metavar=("MIN", "MAX"),
                        help="Inclusive node-count range for each subgraph")
    result.add_argument("--outdegree", nargs="+", type=int, metavar="N",
                        help="Fixed internal maximum outdegree N or inclusive MIN MAX")
    result.add_argument("--k", type=int, default=3, help="Number of Pareto-optimal paths to request [default: 3]")
    result.add_argument("--n-objectives", type=int, default=3, help="Number of base edge cost types [default: 3]")
    result.add_argument("--repetitions", type=int, default=run_mosp.DEFAULTS["eval_repetitions"])
    result.add_argument("--budget-multipliers", nargs="+", type=int, default=[8], help="Independent exploration budgets B/k, including 8.")
    result.add_argument("--suite-seed", type=int)
    result.add_argument("--context-limit", type=int, default=TOKEN_BUDGETS["context_limit"])
    result.add_argument("--bootstrap-samples", type=int, default=run_mosp.DEFAULTS["bootstrap_samples"])
    result.add_argument("--exclude-dataset", action="append", type=run_mosp.resolve_path, default=[])
    result.add_argument("--pilot-suite", type=run_mosp.resolve_path, help="Pilot suite.jsonl to exclude from confirmatory generation.")
    result.add_argument("--vllm-python", type=Path, help="Python interpreter for the vLLM server.")
    result.add_argument("--dry-run", action="store_true", help="Print the resolved design without creating a run.")
    return result


def local_or_hub(value, base):
    candidate = (base / Path(value).expanduser()).resolve()
    return str(candidate) if candidate.is_dir() else value


def checkpoints(args, initial):
    qwen_snapshot = ROOT / "models" / QWEN / ("models--" + initial["model"].replace("/", "--")) / "snapshots" / initial["revision"]
    inkling_snapshot = ROOT / "models" / INKLING
    registered = {
        QWEN: dict(initial, family="qwen", backend="unsloth_nf4"),
        INKLING: dict(model=INKLING_MODEL, revision=INKLING_REVISION, family="inkling", backend="vllm"),
    }
    for name, location in ((QWEN, qwen_snapshot), (INKLING, inkling_snapshot)):
        if (location / "config.json").is_file():
            registered[name]["snapshot"] = str(location)

    if args.models_file:
        additions = json.loads(args.models_file.read_text())
        if not isinstance(additions, dict) or additions.keys() & registered.keys():
            raise ValueError("Models file must map new aliases to checkpoint objects")
        for name, raw in additions.items():
            if not isinstance(raw, dict) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
                raise ValueError(f"Invalid checkpoint alias or descriptor: {name!r}")
            unknown = raw.keys() - {"base", "model", "revision", "family", "adapter", "adapter_revision", "excluded_datasets", "reasoning_efforts"}
            if unknown:
                raise ValueError(f"Unknown checkpoint fields for {name}: {sorted(unknown)}")
            descriptor = dict(raw)
            base = descriptor.pop("base", None)
            if base is not None:
                if base not in (QWEN, INKLING) or {"model", "revision", "family"} & descriptor.keys() or not descriptor.get("adapter"):
                    raise ValueError(f"{name}: base must identify a built-in checkpoint and be paired with an adapter")
                descriptor = dict(registered[base], **descriptor)
            elif descriptor.get("model") and descriptor.get("family") in ("qwen", "inkling"):
                descriptor["backend"] = "vllm"
            else:
                raise ValueError(f"{name}: specify a built-in base plus adapter, or a model and family")
            for field in ("model", "adapter"):
                if field in descriptor:
                    descriptor[field] = local_or_hub(descriptor[field], args.models_file.parent)
            descriptor["excluded_datasets"] = [
                str((args.models_file.parent / Path(path).expanduser()).resolve(strict=True))
                for path in descriptor.get("excluded_datasets", [])
            ]
            registered[name] = descriptor

    selected = args.model or [QWEN, INKLING]
    if len(set(selected)) != len(selected) or any(name not in registered for name in selected):
        raise ValueError(f"Select distinct model aliases from {', '.join(registered)}")
    if len(selected) < 2 and len(set(args.reasoning_effort)) < 2 and args.mode != "smoke":
        raise ValueError("Select at least two checkpoints or request an effort sweep")
    models = {name: registered[name] for name in selected}
    for name, descriptor in models.items():
        for field, revision in (("model", "revision"), ("adapter", "adapter_revision")):
            if field in descriptor and not Path(descriptor[field]).is_dir():
                try:
                    validate_revision(descriptor.get(revision, ""))
                except ValueError as error:
                    raise ValueError(f"{name}: {field} requires a local directory or an immutable {revision}") from error
    return models


def make_config(args, output):
    graphs = args.graphs if args.graphs is not None else ({"pilot": 50, "confirmatory": 200}[args.phase])
    repetitions = args.repetitions
    if args.mode == "smoke":
        graphs, repetitions = 10, 1
    launcher = run_mosp.DEFAULTS
    seed = args.suite_seed
    if seed is None:
        seed = launcher["suite_seed"] + (1000000 if args.phase == "pilot" or args.mode == "smoke" else 0)
    overrides = dict(
        TOKEN_BUDGETS,
        eval_graphs=graphs, eval_repetitions=repetitions, eval_budget_multipliers=args.budget_multipliers,
        context_limit=args.context_limit, bootstrap_samples=args.bootstrap_samples, suite_seed=seed,
        eval_ks=[args.k], objectives=args.n_objectives,
    )
    for field in ("subgraphs", "nodes_per_subgraph", "outdegree"):
        value = getattr(args, field)
        if value is not None:
            overrides[field] = value
    launcher_args = run_mosp.parser().parse_args(["--mode", "prepare"])
    _, resolved, _ = run_mosp.resolve(launcher_args, overrides)
    _, _, config = run_mosp.configurations(output, resolved)
    checkpoints_by_alias = checkpoints(args, config["initial_checkpoint"])
    efforts = list(dict.fromkeys(args.reasoning_effort))
    models, skipped = {}, []
    for alias, spec in checkpoints_by_alias.items():
        compatible = supported_efforts(spec)
        for effort in efforts:
            if effort not in compatible:
                skipped.append(dict(model=alias, reasoning_effort=effort, reason="unsupported by checkpoint"))
                continue
            name = alias if efforts == ["none"] else f"{alias}@{effort}"
            models[name] = dict(spec, model_alias=alias, reasoning_effort=effort)
    if not models:
        raise ValueError("No selected checkpoint supports the requested reasoning efforts")
    reference_alias = args.reference or (QWEN if QWEN in checkpoints_by_alias else next(iter(checkpoints_by_alias)))
    if args.reference and reference_alias not in models and reference_alias not in checkpoints_by_alias:
        raise ValueError(f"Reference {reference_alias!r} is absent from the selected models")
    reference = next((name for name in (reference_alias, f"{reference_alias}@none") if name in models), None)
    if reference is None:
        reference = next((name for name, spec in models.items() if spec["model_alias"] == reference_alias), None)
    if reference is None:
        if args.reference:
            raise ValueError(f"Reference {reference_alias!r} has no compatible reasoning effort")
        reference = next(iter(models))
    exclusions = {str(path.resolve(strict=True)) for path in args.exclude_dataset}
    exclusions.update(path for spec in models.values() for path in spec.get("excluded_datasets", []))
    for file in ("train.jsonl", "validation.jsonl"):
        path = HERE.parent / "data" / file
        if path.is_file():
            exclusions.add(str(path))
    local_vllm = ROOT / "models" / ".vllm-inkling" / "bin" / "python"
    vllm_python = args.vllm_python or (local_vllm if local_vllm.is_file() else Path(sys.executable))
    # Preserve interpreter symlinks so Python sees the virtual environment.
    vllm_python = (ROOT / vllm_python.expanduser()).absolute()
    for field in ("initial_checkpoint", "pre_grpo_checkpoint", "model_output_dirs", "shared_suite", "reasoning_effort"):
        del config[field]
    config.update(
        phase=args.phase, models=models, reference=reference, training_runs=[], training_run_count=0,
        reasoning_efforts=efforts, skipped_model_efforts=skipped,
        excluded_datasets=sorted(exclusions), validation_dataset=None,
        pilot_suite=str(args.pilot_suite.resolve(strict=True)) if args.pilot_suite else None,
        vllm_python=str(vllm_python), smoke=args.mode == "smoke", output=str(output), selection_k=args.k,
    )
    return config


def task_cells(config):
    for multiplier in config["budget_multipliers"]:
        for k in config["ks"]:
            for repetition in range(config["repetitions"]):
                yield EXPLORE, k, multiplier, repetition
    selection_k = config.get("selection_k", 2)  # Earlier saved suites used k=2 for selection.
    for repetition in range(config["repetitions"]):
        yield SELECT, selection_k, 8, repetition


def prepare(config, output):
    from grpo_mosp import eval_baselines as evaluation

    output.mkdir(parents=True, exist_ok=False)
    with artifact_environment(output):
        print(f"MOSP comparison run: {output}", flush=True)
        for skipped in config.get("skipped_model_efforts", []):
            print(f"Skipping {skipped['model']} at {skipped['reasoning_effort']} ({skipped['reason']})")
        evaluation.prepare(config, output / "suite")


def read_suite(config, output, *, verify_sources=True):
    from grpo_mosp import eval_baselines as evaluation

    directory = output / "suite"
    manifest = json.loads((directory / "suite_manifest.json").read_text())
    if manifest["config_id"] != evaluation.digest(config):
        raise ValueError("Run config changed after suite freezing")
    for name, expected in (("suite.jsonl", manifest["suite_id"]), ("transcripts.jsonl", manifest["transcripts_id"])):
        if evaluation.file_hash(directory / name) != expected:
            raise ValueError(f"Frozen suite artifact changed: {name}")
    if verify_sources:
        evaluation.verify_protocol_sources(manifest["protocol_sources"], "MOSP protocol changed after suite freezing")
    return evaluation.read_jsonl(directory / "suite.jsonl"), manifest


def checkpoint_identity(spec, evaluation, local_identities):
    identity = evaluation.checkpoint_id(spec)
    if "snapshot" in spec:
        snapshot = spec["snapshot"]
        if snapshot not in local_identities:
            local_identities[snapshot] = evaluation.checkpoint_id({"model": snapshot})
        local = local_identities[snapshot]
        identity["snapshot_files"] = local["model_files"]
        identity["checkpoint_id"] = evaluation.digest([identity["checkpoint_id"], local["checkpoint_id"]])
    return identity


def evaluate(config, output):
    import gc
    import time

    import torch

    from grpo_mosp import eval_baselines as evaluation
    from grpo_mosp.dataset import Instance
    from grpo_mosp.reporting import Progress
    from grpo_mosp.run_artifacts import console_log

    suite, manifest = read_suite(config, output)
    if (output / "models").exists():
        raise FileExistsError("This run already contains evaluation artifacts. Choose a fresh run.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for MOSP checkpoint inference")
    for filename, expected in manifest["excluded_files"].items():
        if evaluation.file_hash(filename) != expected:
            raise ValueError(f"Suite exclusion changed after preparation: {filename}")
    local_identities = {}
    checkpoints = {
        name: checkpoint_identity(spec, evaluation, local_identities)
        for name, spec in config["models"].items()
    }
    selection_k = config.get("selection_k", 2)
    transcripts = {
        tuple(row["key"]): row for row in evaluation.read_jsonl(output / "suite" / "transcripts.jsonl")
        if row["key"][1:3] == [selection_k, 8]
    }
    cells = list(task_cells(config))
    if config["smoke"]:
        suite = suite[:1]
        cells = [(EXPLORE, selection_k, 8, 0), (SELECT, selection_k, 8, 0)]

    (output / "models").mkdir()
    evaluation.write_json(output / "evaluation_manifest.json", dict(
        suite_id=manifest["suite_id"], config_id=manifest["config_id"], checkpoints=checkpoints,
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        sources={str(path.relative_to(ROOT)): evaluation.file_hash(path) for path in
                 (Path(__file__).resolve(), HERE / "inference.py", HERE.parent / "experiment_arc3" / "duck" / "vllm_backend.py")},
    ))
    completed = {}
    for name, spec in config["models"].items():
        directory = output / "models" / name
        directory.mkdir()
        task_path = directory / "tasks.jsonl"
        progress = Progress(f"{name} | MOSP tasks", len(suite) * len(cells))
        with console_log(directory / "log.txt"), task_path.open("x", buffering=1) as stream:
            started = time.perf_counter()
            with load_policy(name, spec, config, directory) as (policy, backend):
                load_seconds = time.perf_counter() - started
                started = time.perf_counter()
                with torch.inference_mode():
                    # This exercises an actual branching decision before timing.
                    context = policy.prompt([dict(role="user", content="Ready.")])
                    if policy.reasoner is not None:
                        context.extend(policy.reasoner(context, 8))
                    policy.sample(context, ['{"move_to":"a"}', '{"move_to":"b"}'])
                evaluation.sync(config["device"])
                evaluation.write_json(directory / "backend.json", dict(
                    backend, load_seconds=load_seconds, warmup_seconds=time.perf_counter() - started,
                ))
                for graph in suite:
                    instance = Instance.restore(graph["instance"])
                    for mode, k, multiplier, repetition in cells:
                        key = [graph["graph_id"], k, multiplier, repetition]
                        seed = int(evaluation.digest([config["evaluation_seed"], mode, key])[:15], 16)
                        transcript = transcripts[tuple(key)] if mode == SELECT else None
                        task = evaluation.evaluate_task(policy, instance, k, multiplier, seed, config, transcript)
                        task.update(
                            {field: graph[field] for field in GRAPH_FIELDS}, model_id=name,
                            checkpoint_id=checkpoints[name]["checkpoint_id"], mode=mode, k=k, B=k * multiplier,
                            model_alias=spec.get("model_alias", name), reasoning_effort=spec.get("reasoning_effort", "none"),
                            budget_multiplier=multiplier, repetition=repetition, sampling_seed=seed,
                        )
                        stream.write(json.dumps(task) + "\n")
                        if config["smoke"]:
                            print(f"{name} | {mode} | {task['status']} | S={task['metrics']['S']:.3f}")
                            if task["status"] != "ok" or task["metrics"]["protocol_failure"]:
                                raise RuntimeError(f"{name} failed the MOSP smoke task in {mode}")
                        progress.advance()
                del policy
        gc.collect()
        torch.cuda.empty_cache()
        completed[name] = evaluation.file_hash(task_path)
    evaluation.write_json(output / "completed.json", dict(tasks=len(suite) * len(cells) * len(completed), files=completed))


def summarize(config, output):
    import csv

    from grpo_mosp import eval_baselines as evaluation

    suite, _ = read_suite(config, output, verify_sources=False)
    completed = json.loads((output / "completed.json").read_text())
    if config["smoke"]:
        raise ValueError("A smoke run has no paired population estimates")
    cells = set(task_cells(config))
    graphs = {row["graph_id"]: row for row in suite}
    expected = {(graph_id, *cell) for graph_id in graphs for cell in cells}
    rows = []
    for name in config["models"]:
        path = output / "models" / name / "tasks.jsonl"
        if evaluation.file_hash(path) != completed["files"].get(name):
            raise ValueError(f"Task results changed after completion: {name}")
        tasks = evaluation.read_jsonl(path)
        actual = {(task["graph_id"], task["mode"], task["k"], task["budget_multiplier"], task["repetition"])
                  for task in tasks}
        if len(tasks) != len(expected) or actual != expected:
            raise ValueError(f"Missing, duplicated, or unexpected task cells for {name}")
        for task in tasks:
            graph = graphs[task["graph_id"]]
            if (task["model_id"] != name or task["B"] != task["k"] * task["budget_multiplier"]
                    or any(task[field] != graph[field] for field in GRAPH_FIELDS)
                    or any(not math.isfinite(task["metrics"][metric]) for metric in evaluation.METRICS)):
                raise ValueError(f"Invalid task record for {name}")
        rows.extend(tasks)

    reference = config["reference"]
    comparisons = []
    precision = []
    markdown = [
        "# Paired MOSP checkpoint comparison", "",
        f"Phase **{config['phase']}**. Reference **{reference}**.", "",
        "S is the fraction of requested slots filled by distinct, traversed, globally Pareto-optimal paths.", "",
        "| Model | Domain | Mode | Reference S | Model S | Difference (pp) | Paired 95% CI (pp) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, multiplier in [(EXPLORE, b) for b in config["budget_multipliers"]] + [(SELECT, 8)]:
        ks = config["ks"] if mode == EXPLORE else [config.get("selection_k", 2)]
        subset = [task for task in rows if task["mode"] == mode and task["budget_multiplier"] == multiplier]
        means = evaluation.family_means(subset, ks)
        for domain in evaluation.DOMAINS:
            metadata = {row["family_id"]: row for row in suite if row["domain"] == domain}
            weights = {(domain, difficulty): weight for difficulty, weight in config["difficulty_weights"].items()}
            for name in config["models"]:
                if name == reference:
                    continue
                seed = int(evaluation.digest([config["bootstrap_seed"], mode, multiplier, domain])[:15], 16)
                point, low, high = evaluation.bootstrap_pair(
                    means, metadata, [name], reference, weights, config["bootstrap_samples"], seed,
                )
                for index, metric in enumerate(evaluation.METRICS):
                    comparisons.append(dict(
                        model=name, reference=reference, domain=domain, mode=mode, budget_multiplier=multiplier,
                        primary=mode == EXPLORE and multiplier == 8 and domain == "in_distribution",
                        graph_families=len(metadata), metric=metric, reference_mean=point[0, index], model_mean=point[1, index],
                        difference=point[2, index], ci_low=low[2, index], ci_high=high[2, index],
                    ))
                if multiplier == 8:
                    markdown.append(
                        f"| {name} | {domain} | {mode} | {point[0, 0]:.1%} | {point[1, 0]:.1%} | "
                        f"{100 * point[2, 0]:+.1f} | [{100 * low[2, 0]:+.1f}, {100 * high[2, 0]:+.1f}] |"
                    )
                if config["phase"] == "pilot" and domain == "in_distribution" and mode == EXPLORE and multiplier == 8:
                    for count in (40, 80, 120, 200):
                        _, projected_low, projected_high = evaluation.bootstrap_pair(
                            means, metadata, [name], reference, weights, config["bootstrap_samples"], seed,
                            projected_graphs=count,
                        )
                        precision.append(dict(model=name, reference=reference, in_distribution_families=count,
                                              projected_halfwidth_pp=50 * (projected_high[2, 0] - projected_low[2, 0])))

    for filename, table in (("comparison.csv", comparisons), ("pilot_precision.csv", precision)):
        if table:
            with (output / filename).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=table[0])
                writer.writeheader()
                writer.writerows(table)
    markdown.extend([
        "", "The primary estimate uses independent exploration on in-distribution graphs at B=8k. "
        "The provisional practical target is +5 percentage points. An interval spanning zero is inconclusive.",
        "", "Each bootstrap draw pairs graph families within the fixed difficulty strata. "
        "Repetitions and k values are averaged within each family.",
    ])
    (output / "comparison.md").write_text("\n".join(markdown) + "\n")
    print(f"Paired comparison: {output / 'comparison.md'}")
    return suite, rows


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.mode in ("eval", "summarize"):
        if args.output is None:
            cli.error("--output is required for eval and summarize")
        output = args.output
        config = json.loads((output / "suite" / "suite_manifest.json").read_text())["config"]
    else:
        timestamp = datetime.now(ZoneInfo(RUN_TIMEZONE)).strftime(TIMESTAMP_FORMAT)
        output = args.output or HERE / "runs" / timestamp
        try:
            config = make_config(args, output)
        except (FileNotFoundError, ValueError) as error:
            cli.error(str(error))

    if args.dry_run:
        print(json.dumps(dict(mode=args.mode, **config), indent=2))
        return
    if args.mode in ("all", "prepare", "smoke"):
        prepare(config, output)
    if args.mode in ("all", "smoke", "eval", "summarize"):
        with artifact_environment(output):
            if args.mode != "summarize":
                evaluate(config, output)
            if not config["smoke"] or args.mode == "summarize":
                from grpo_mosp.experiment_mosp.post_hoc import run_post_hoc

                suite, tasks = summarize(config, output)
                run_post_hoc(config, output, suite, tasks)


if __name__ == "__main__":
    main()
