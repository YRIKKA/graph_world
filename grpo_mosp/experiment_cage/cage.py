"""The official Scenario2 simulator and Blue observation adapter."""

import hashlib
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


CAGE_REVISION = "26ce1c1253fa9e2e73f25e6a7f2da32860c11257"
CAGE_VERSION = "2.1"
OPPONENTS = ("B-line", "Meander", "Sleep")
HORIZONS = (30, 50, 100)
EPISODES_PER_CELL = 1000


def seed_for(*parts):
    value = repr(parts).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


@dataclass(frozen=True)
class Task:
    task_id: str
    opponent: str
    horizon: int
    episode: int
    simulator_seed: int


def select_tasks(count, seed, benchmark_seed):
    tasks = [
        Task(f"{opponent}-{horizon}-{episode:04}", opponent, horizon, episode,
             seed_for(benchmark_seed, opponent, horizon, episode))
        for horizon in HORIZONS
        for opponent in OPPONENTS
        for episode in range(EPISODES_PER_CELL)
    ]
    if count is None:
        return tasks
    indices = sorted(random.Random(seed).sample(range(len(tasks)), count))
    return [tasks[index] for index in indices]


class OfficialCage:
    def __init__(self, checkout, dependencies):
        self.source = checkout.resolve() / "CybORG"
        if not (self.source / "CybORG" / "version.txt").is_file():
            raise ValueError(f"Missing official CAGE 2 checkout at {checkout}. See the experiment README.")
        revision = subprocess.run(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], check=True, capture_output=True, text=True,
        ).stdout.strip()
        if revision != CAGE_REVISION:
            raise ValueError(f"Expected CAGE 2 revision {CAGE_REVISION}, found {revision}")

        if dependencies.is_dir():
            sys.path.insert(0, str(dependencies.resolve()))
        sys.path.insert(0, str(self.source))
        import numpy
        import CybORG as package
        from CybORG.Agents import B_lineAgent, RedMeanderAgent, SleepAgent
        from CybORG.Agents.Wrappers import ChallengeWrapper

        if package.CYBORG_VERSION.strip() != CAGE_VERSION or Path(package.__file__).resolve().parent.parent != self.source:
            raise ValueError("The imported CybORG package must come from the pinned v2.1 checkout")
        self.scenario = self.source / "CybORG" / "Shared" / "Scenarios" / "Scenario2.yaml"
        self.cyborg = package.CybORG
        self.wrapper = ChallengeWrapper
        self.numpy = numpy
        self.opponents = dict(zip(OPPONENTS, (B_lineAgent, RedMeanderAgent, SleepAgent), strict=True))

    def start(self, task):
        random.seed(task.simulator_seed)
        self.numpy.random.seed(task.simulator_seed)
        simulator = self.cyborg(str(self.scenario), "sim", agents={"Red": self.opponents[task.opponent]})
        env = self.wrapper(env=simulator, agent_name="Blue")
        env.reset()
        return env


def blue_actions(env):
    """Use the enum the official wrapper will execute on this turn."""
    return [
        {
            "action_id": index,
            "action": type(action).__name__,
            "hostname": getattr(action, "hostname", None),
        }
        for index, action in enumerate(env.get_attr("possible_actions"))
    ]


def blue_observation(env):
    """Render the same activity and compromise labels used in the official Blue vector."""
    # ChallengeWrapper owns OpenAIGymWrapper, EnumActionWrapper, and BlueTableWrapper.
    blue_table = env.env.env.env
    return [
        {"hostname": host, "activity": row[3], "compromised": row[4]}
        for host, row in blue_table.info.items()
    ]
