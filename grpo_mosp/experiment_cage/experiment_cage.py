"""Evaluate frozen local language models as Blue in official CAGE Challenge 2."""

import argparse
import json
import math
import re
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO))

from grpo_mosp.experiment_arc3.duck.vllm_backend import serve_vllm
from grpo_mosp.experiment_cage.cage import (
    CAGE_REVISION, CAGE_VERSION, EPISODES_PER_CELL, HORIZONS, OPPONENTS, OfficialCage,
    blue_actions, blue_observation, seed_for, select_tasks,
)
from grpo_mosp.experiment_cage.diversity import (
    DIVERSITY_STRATEGIES, STRATEGY_PROFILES, action_key, branch_point, coa_guidance,
)
from grpo_mosp.experiment_cage.metrics import COST_FIELDS, OPERATIONAL_FIELDS, operational_success, report, turn_costs
from grpo_mosp.experiment_mosp.inference import CompletionBackend, EFFORTS, supported_efforts
from grpo_mosp.run_artifacts import console_log

QWEN_REVISION = "8aa5f05d26b7205477066e1449e0af13f762a299"
INKLING_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
DEFAULT_MODELS = {
    "qwen-frozen": ("unsloth/Qwen3.8-27B-unsloth-bnb-4bit", QWEN_REVISION,
                    REPO / "models/qwen-frozen/models--unsloth--Qwen3.8-27B-unsloth-bnb-4bit/snapshots"
                    / QWEN_REVISION),
    "inkling-mini": ("thinkingmachines/Inkling-2-Mini", INKLING_REVISION, REPO / "models/inkling-mini"),
}
ACTION_TOKENS = 8
SAMPLING_FLAGS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                  "frequency_penalty", "repetition_penalty")
SYSTEM_PROMPT = (
    "You are the Blue defender in CAGE Challenge 2. Protect the enterprise network and keep "
    "the operational service available. You have partial observations. Compromise labels are "
    "estimates, and scans alone do not imply compromise. For each turn select exactly one "
    "action from the supplied menu. Reply with only its integer ID. Analyse investigates a "
    "host, Remove addresses unprivileged compromise, and Restore can clear privileged "
    "compromise but costs one point. Decoys can reveal or impede hostile activity."
)


def json_text(value, *, pretty=False):
    return json.dumps(value, indent=2 if pretty else None, ensure_ascii=False, default=str)


def resolve_models(names):
    models = {}
    for name in names:
        alias, custom, location = name.partition("=")
        alias = {"qwen": "qwen-frozen", "inkling": "inkling-mini"}.get(alias, alias)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias):
            raise ValueError(f"Invalid model alias {alias!r}")
        if custom:
            if not location or alias in DEFAULT_MODELS:
                raise ValueError("Use a new alias in ALIAS=PATH for a custom frozen snapshot")
            snapshot = Path(location).expanduser().resolve()
            model = alias
            revision = snapshot.name if snapshot.parent.name == "snapshots" else None
        else:
            if alias not in DEFAULT_MODELS:
                raise ValueError(f"Unknown model {alias!r}; choose qwen-frozen, inkling-mini, or ALIAS=PATH")
            model, revision, snapshot = DEFAULT_MODELS[alias]
        if (snapshot / "adapter_config.json").exists():
            raise ValueError(f"Expected a frozen base checkpoint at {snapshot}, found an adapter")
        with (snapshot / "config.json").open() as file:
            model_type = json.load(file)["model_type"]
        family = next((name for name in ("inkling", "qwen") if model_type.startswith(name)), None)
        if family is None or not (snapshot / "tokenizer.json").is_file():
            raise ValueError(f"Expected a local Qwen or Inkling checkpoint with a tokenizer at {snapshot}")
        if alias in models:
            raise ValueError(f"Model alias is repeated: {alias}")
        models[alias] = dict(model=model, revision=revision, snapshot=snapshot, family=family, backend="vllm")
    return models


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", "--model", nargs="+", action="extend",
                        help="Local checkpoint aliases or ALIAS=PATH")
    parser.add_argument("--reasoning-efforts", "--reasoning-effort", nargs="+", action="extend", choices=EFFORTS,
                        help="Run one condition per model and effort")
    parser.add_argument("--thinking-enabled", action=argparse.BooleanOptionalAction,
                        help="Default to medium when enabled, and none when disabled")
    parser.add_argument("--n-tasks", type=int, help="Randomly sample this many tasks from the 9,000 episodes")
    parser.add_argument("--k", type=int, default=3, help="Number of courses of action to generate per task")
    parser.add_argument("--diversity-strategy", nargs="+", action="extend", choices=DIVERSITY_STRATEGIES,
                        help="Run one condition per selected diversity strategy (default: branch)")
    parser.add_argument("--seed", type=int, default=0, help="Task sampling and model generation seed")
    parser.add_argument("--benchmark-seed", type=int, default=153, help="Base seed for simulator episodes")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=0, help="0 disables top-k filtering")
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--reasoning-tokens", type=int, default=512)
    parser.add_argument("--history-turns", type=int, default=8, help="Past turns included in the model prompt")
    parser.add_argument("--context-limit", type=int, default=8192)
    parser.add_argument("--metrics-only", type=Path, metavar="RUN",
                        help="Analyze a completed CAGE run with no new model inference")
    parser.add_argument("--cage-checkout", type=Path, default=HERE / ".cyborg")
    parser.add_argument("--vllm-python", type=Path, default=Path.home() / "miniconda/envs/vllm/bin/python")
    parser.add_argument("--inkling-vllm-python", type=Path, default=REPO / "models/.vllm-inkling/bin/python")
    args = parser.parse_args(argv)
    args.models = args.models or list(DEFAULT_MODELS)
    args.diversity_strategy = list(dict.fromkeys(args.diversity_strategy or ["branch"]))

    benchmark_size = len(OPPONENTS) * len(HORIZONS) * EPISODES_PER_CELL
    if args.n_tasks is not None and not 1 <= args.n_tasks <= benchmark_size:
        parser.error(f"--n-tasks must be between 1 and {benchmark_size}")
    if args.k < 1 or args.history_turns < 0 or args.reasoning_tokens < 1:
        parser.error("Require k and reasoning-tokens >= 1 and history-turns >= 0")
    if args.context_limit <= args.reasoning_tokens + ACTION_TOKENS:
        parser.error("--context-limit must leave room for the prompt and both generation stages")
    if (any(not math.isfinite(getattr(args, name)) for name in SAMPLING_FLAGS)
            or not 0 <= args.temperature <= 2 or not 0 < args.top_p <= 1 or args.top_k < 0
            or not 0 <= args.min_p <= 1 or not 0 < args.repetition_penalty <= 2
            or max(abs(args.presence_penalty), abs(args.frequency_penalty)) > 2):
        parser.error("Invalid sampling parameters. Use probabilities in [0, 1], top-p > 0, "
                     "temperature in [0, 2], top-k >= 0, presence/frequency penalties in [-2, 2], "
                     "and repetition penalty in (0, 2].")
    efforts = list(dict.fromkeys(args.reasoning_efforts or ["medium" if args.thinking_enabled else "none"]))
    if args.thinking_enabled is not None and any((effort != "none") != args.thinking_enabled for effort in efforts):
        parser.error("Thinking flags conflict with the requested reasoning efforts")
    return args, efforts


def messages_for(observation, menu, history, turn, history_turns, guidance):
    hosts = "\n".join(
        f"{host['hostname']} | {host['activity']} | {host['compromised']}" for host in observation
    )
    actions = "\n".join(
        f"{action['action_id']} {action['action']}{' ' + action['hostname'] if action['hostname'] else ''}"
        for action in menu
    )
    past = "\n".join(history[-history_turns:]) if history_turns else ""
    priority = f"\n\n{guidance}" if guidance else ""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Turn {turn}{priority}\n\nRecent decisions and observed activity\n{past or 'None'}"
            f"\n\nCurrent Blue observation (host | activity | estimated compromise)\n{hosts}"
            f"\n\nAction IDs available this turn\n{actions}\n\nChoose one integer ID."
        )},
    ]


def choose_action(runtime, messages, menu, args, generation_seed):
    prompt = runtime.apply_chat_template(messages)
    sampling = {flag: getattr(args, flag) for flag in SAMPLING_FLAGS}
    generation = dict(add_special_tokens=False, **sampling)
    reasoning = None
    if runtime.effort != "none":
        inkling = runtime.family == "inkling"
        stop = "<|end_message|>" if inkling else "</think>"
        suffix = "<|end_message|><|message_model|><|content_text|>" if inkling else "</think>\n\n"
        stop_id, = runtime.encode(stop, add_special_tokens=False)
        suffix_ids = runtime.encode(suffix, add_special_tokens=False)
        available = args.context_limit - len(prompt) - len(suffix_ids) - ACTION_TOKENS
        if available < 1:
            raise ValueError("CAGE turn exceeds the model context limit before reasoning")
        response = runtime.request(
            "/v1/completions", prompt=prompt, max_tokens=min(args.reasoning_tokens, available),
            stop_token_ids=[stop_id], ignore_eos=True, return_token_ids=True,
            seed=generation_seed, **generation,
        )
        choice, = response["choices"]
        reasoning_ids = choice["token_ids"]
        if reasoning_ids and reasoning_ids[-1] == stop_id:
            reasoning_ids = reasoning_ids[:-1]
        reasoning = dict(text=choice["text"], usage=response.get("usage"), finish=choice.get("finish_reason"))
        prompt = [*prompt, *reasoning_ids, *suffix_ids]
    if len(prompt) + ACTION_TOKENS > args.context_limit:
        raise ValueError("CAGE turn exceeds the model context limit before action selection")

    choices = [str(action["action_id"]) for action in menu]
    response = runtime.request(
        "/v1/completions", prompt=prompt, max_tokens=ACTION_TOKENS,
        structured_outputs={"choice": choices}, seed=(generation_seed + 1) % 2**32, **generation,
    )
    choice, = response["choices"]
    text = choice["text"].strip()
    if text not in choices:
        raise RuntimeError(f"Constrained action response {text!r} was outside the official Blue menu")
    return int(text), dict(text=text, usage=response.get("usage"), finish=choice.get("finish_reason"),
                           reasoning=reasoning)


def generation_tokens(response):
    stages = [response]
    if response.get("reasoning") is not None:
        stages.append(response["reasoning"])
    counts = [(stage.get("usage") or {}).get("total_tokens") for stage in stages]
    return sum(counts) if all(type(count) is int and count >= 0 for count in counts) else None


def play_episode(simulator, task, runtime, args, attempt, write_turn, *,
                 guidance="", prefix=(), excluded_actions=()):
    env = simulator.start(task)
    records, history = [], []
    for turn in range(1, task.horizon + 1):
        menu = blue_actions(env)
        observation = blue_observation(env)
        generation_seed = None
        seconds, tokens = 0.0, 0
        replayed = turn <= len(prefix)
        decision_guidance = guidance
        if replayed:
            expected = prefix[turn - 1]
            action_id = expected["action"]["action_id"]
            response = None
            decision_guidance = ""
            if observation != expected["observation"] or menu[action_id] != expected["action"]:
                raise RuntimeError(f"CAGE replay changed the Blue observation or action at turn {turn}")
        else:
            choices = menu
            if turn == len(prefix) + 1 and excluded_actions:
                choices = [action for action in menu if action_key(action) not in excluded_actions]
                if not choices:
                    raise ValueError(f"--k exceeds the distinct Blue actions at the branch on turn {turn}")
                decision_guidance = (
                    "This turn is the shared decision point. Choose a plausible defensive response "
                    "from the available alternatives, then adapt to the observations that follow."
                )
            messages = messages_for(observation, choices, history, turn, args.history_turns, decision_guidance)
            generation_seed = seed_for(args.seed, task.task_id, attempt, turn)
            started = time.perf_counter()
            action_id, response = choose_action(runtime, messages, choices, args, generation_seed)
            seconds = time.perf_counter() - started
            tokens = generation_tokens(response)

        action = menu[action_id]
        _, reward, done, _ = env.step(action_id)
        costs, operational = turn_costs(env)
        record = dict(turn=turn, seed=generation_seed, observation=observation, action=action,
                      model_output=response, reward=float(reward), next_observation=blue_observation(env),
                      done=bool(done), replayed=replayed, guidance=decision_guidance or None,
                      reward_costs=costs, operational=operational,
                      generation_seconds=seconds, generation_tokens=tokens)
        if replayed and any(record[field] != expected[field] for field in ("reward", "next_observation", "done", "reward_costs", "operational")):
            raise RuntimeError(f"CAGE replay changed the outcome at turn {turn}")
        records.append(record)
        write_turn(record)
        active = ", ".join(
            f"{host['hostname']} {host['activity']}/{host['compromised']}"
            for host in record["next_observation"] if host["activity"] != "None" or host["compromised"] != "No"
        )
        history.append(f"{turn}: {action['action']} {action['hostname'] or ''} -> {active or 'no alerts'}")
    return records, operational_success(env)


def evaluate_condition(simulator, tasks, runtime, args, directory, diversity_strategy):
    scores = defaultdict(list)
    shortfalls = 0
    with (
        (directory / "turns.jsonl").open("w", buffering=1) as turns,
        (directory / "attempts.jsonl").open("w", buffering=1) as attempts,
        (directory / "coas.jsonl").open("w", buffering=1) as coas,
    ):
        for task in tasks:
            print(f"Task {task.task_id} · simulator seed {task.simulator_seed}")
            selected, returns, previous_traces = {}, [], []
            point, point_reason, prefix, excluded_actions = None, None, (), set()
            for attempt in range(1, args.k + 1):
                profile, guidance = coa_guidance(diversity_strategy, attempt, previous_traces)
                print(f"Attempt {attempt}" + (f" · {profile}" if profile else ""))

                def write_turn(record):
                    print(json_text(dict(task_id=task.task_id, attempt=attempt, **record)), file=turns)
                    print(json_text(record, pretty=True))

                rollout, success = play_episode(
                    simulator, task, runtime, args, attempt, write_turn,
                    guidance=guidance, prefix=prefix, excluded_actions=excluded_actions,
                )
                trace = [turn["action"] for turn in rollout]
                total = math.fsum(turn["reward"] for turn in rollout)
                if diversity_strategy == "branch":
                    if attempt == 1:
                        point, point_reason = branch_point(rollout)
                        prefix = rollout[:point - 1]
                        print(f"Shared branch point · turn {point} · {point_reason}")
                    excluded_actions.add(action_key(trace[point - 1]))
                if diversity_strategy == "summary":
                    previous_traces.append(trace)

                signature = tuple(map(action_key, trace))
                duplicate_of = selected.get(signature)
                costs = {key: math.fsum(turn["reward_costs"][key] for turn in rollout) for key in COST_FIELDS}
                operational = {key: sum(turn["operational"][key] for turn in rollout) for key in OPERATIONAL_FIELDS}
                tokens = [turn["generation_tokens"] for turn in rollout]
                record = dict(task_id=task.task_id, attempt=attempt, episode_return=total, reward_costs=costs,
                              operational=operational,
                              generation_seconds=math.fsum(turn["generation_seconds"] for turn in rollout),
                              generation_tokens=sum(tokens) if None not in tokens else None,
                              success=success, duplicate_of=duplicate_of, ordered_trace=trace, profile=profile,
                              branch_turn=point, branch_reason=point_reason)
                print(json_text(record), file=attempts)
                returns.append(total)
                if duplicate_of is None:
                    selected[signature] = attempt
                    print(json_text(record), file=coas)
                print(f"Attempt {attempt} return {total:.3f} · distinct COAs {len(selected)}/{args.k}"
                      + (f" · duplicate of attempt {duplicate_of}" if duplicate_of is not None else ""))
            if len(selected) < args.k:
                shortfalls += 1
                print(f"COA shortfall for {task.task_id}: {len(selected)}/{args.k} unique traces")
            scores[(task.opponent, task.horizon)].append(mean(returns))

    cells = [
        dict(opponent=opponent, horizon=horizon, tasks=len(returns), mean_episode_return=mean(returns))
        for (opponent, horizon), returns in sorted(scores.items())
    ]
    complete_suite = len(tasks) == len(OPPONENTS) * len(HORIZONS) * EPISODES_PER_CELL
    return dict(
        cells=cells, tasks=len(tasks), tasks_with_coa_shortfall=shortfalls,
        mean_episode_return=mean(value for returns in scores.values() for value in returns),
        cage_score=sum(cell["mean_episode_return"] for cell in cells) if complete_suite else None,
    )


def run(args, efforts, models, tasks, directory):
    simulator = OfficialCage(args.cage_checkout, HERE / ".deps")
    from tokenizers import Tokenizer

    summaries = {}
    for alias, spec in models.items():
        model_dir = directory / alias
        model_dir.mkdir()
        tokenizer = Tokenizer.from_file(str(spec["snapshot"] / "tokenizer.json"))
        python = args.inkling_vllm_python if spec["family"] == "inkling" else args.vllm_python
        log_path = model_dir / "model_server.log"
        started = time.monotonic()
        print(f"Starting {alias} via {python} · server log {log_path}")
        try:
            with serve_vllm(str(python), spec["snapshot"], alias, log_path,
                            context_limit=args.context_limit, concurrent_jobs=1, family=spec["family"],
                            plain_completion=True) as address:
                for effort, strategy in product(efforts, args.diversity_strategy):
                    condition = f"{alias}/{effort}/{strategy}"
                    condition_dir = directory / condition
                    condition_dir.mkdir(parents=True)
                    effective_effort = "xhigh" if spec["family"] == "qwen" and effort == "high" else effort
                    runtime = CompletionBackend(address.removesuffix("/v1"), alias, spec["family"], tokenizer,
                                                effort=effective_effort)
                    print(f"Condition {condition} · native effort {effective_effort}")
                    summary = evaluate_condition(simulator, tasks, runtime, args, condition_dir, strategy)
                    summary.update(reasoning_effort=effort, effective_reasoning_effort=effective_effort,
                                   thinking_enabled=effective_effort != "none", diversity_strategy=strategy)
                    (condition_dir / "summary.json").write_text(json_text(summary, pretty=True) + "\n")
                    summaries[condition] = summary
                    (directory / "summary.json").write_text(json_text(summaries, pretty=True) + "\n")
                    print(json_text(summary, pretty=True))
        finally:
            if log_path.is_file():
                print(f"vLLM output for {alias}")
                print(log_path.read_text(errors="replace"), end="")
            print(f"{alias} wall time {time.monotonic() - started:.1f}s")


def report_run(directory, checkout):
    report(directory)
    command = [
        sys.executable, "-B", "-m", "grpo_mosp.experiment_cage.coa_metrics_cage",
        "--run", str(directory), "--cage-checkout", str(checkout.resolve()),
    ]
    with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True) as analysis:
        for line in analysis.stdout:
            print(line, end="")
        if analysis.wait():
            raise subprocess.CalledProcessError(analysis.returncode, command)


def main(argv=None):
    args, efforts = parse_args(argv)
    if args.metrics_only:
        directory = args.metrics_only.resolve()
        if not (directory / "config.json").is_file():
            raise ValueError(f"Expected a saved CAGE run at {directory}")
        with console_log(directory / "log.txt"):
            report_run(directory, args.cage_checkout)
        return 0
    models = resolve_models(args.models)
    for alias, spec in models.items():
        unsupported = set(efforts) - supported_efforts(spec)
        if unsupported:
            raise ValueError(f"{alias} does not support native efforts {sorted(unsupported)}")
    tasks = select_tasks(args.n_tasks, args.seed, args.benchmark_seed)
    directory = HERE / "runs" / datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    directory.mkdir(parents=True)
    config = dict(
        cli={f"--{key.replace('_', '-')}": value for key, value in vars(args).items()},
        models=models, reasoning_efforts=efforts, cage_version=CAGE_VERSION, cage_revision=CAGE_REVISION,
        scenario="Scenario2", opponents=OPPONENTS, episode_horizons=HORIZONS,
        episodes_per_benchmark_cell=EPISODES_PER_CELL, selected_tasks=len(tasks), action_tokens=ACTION_TOKENS,
        request_timeout_seconds=240, system_prompt=SYSTEM_PROMPT, strategy_profiles=STRATEGY_PROFILES,
    )
    with console_log(directory / "log.txt"):
        print(f"Run directory {directory}")
        print(json_text(config, pretty=True))
        (directory / "config.json").write_text(json_text(config, pretty=True) + "\n")
        (directory / "tasks.json").write_text(json_text([asdict(task) for task in tasks], pretty=True) + "\n")
        try:
            run(args, efforts, models, tasks, directory)
            report_run(directory, args.cage_checkout)
        except Exception:
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
