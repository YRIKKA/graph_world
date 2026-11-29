"""Adapt Tufa game records and human-readable reports for local evaluation."""

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock

from arcengine import FrameDataRaw, GameAction
from taaf.benchmark import Benchmark
from taaf.game import GameState
from taaf.game_api import GameAPI

from ..durations import format_duration


@contextmanager
def wallclock_reporting():
    """Use the same elapsed-time format in TAAF's console and file reports."""
    from taaf import diagnostics

    original_summary = diagnostics.run_summary_text
    original_duration = diagnostics._format_duration

    def run_summary_text(benchmark):
        summary = original_summary(benchmark)
        total = sum(diagnostics._total_wallclock(run) for run in benchmark.game_runs)
        return "\n".join(
            f"total wallclock: {format_duration(total)}" if line.startswith("total wallclock: ") else line
            for line in summary.split("\n")
        )

    def format_timedelta(duration):
        return format_duration(duration.total_seconds())

    diagnostics.run_summary_text = run_summary_text
    diagnostics._format_duration = format_timedelta
    try:
        yield
    finally:
        diagnostics.run_summary_text = original_summary
        diagnostics._format_duration = original_duration


class ReportingBenchmark(Benchmark):
    def _generate_diagnostics(self):
        if self.job_dir is None:
            return
        from taaf import diagnostics

        started = time.monotonic()
        diagnostics.generate_run_html(self, self.job_dir / "diagnostics.html")
        diagnostics.generate_run_summary_txt(self, self.job_dir / "summary.txt")
        elapsed = format_duration(time.monotonic() - started)
        print(f"benchmark: regenerated diagnostics in {self.job_dir} in {elapsed}")


_reset_lock = Lock()


@dataclass
class ReportingGame(GameAPI):
    opening_frame: FrameDataRaw = field(kw_only=True)
    human_actions: list[int] | None = field(kw_only=True)
    title: str = field(kw_only=True)
    level_retries: dict[int, int] = field(default_factory=dict, init=False)
    on_finished = None

    def _start_game(self, session):
        self._scheduled_session = session
        self.game_id = self.env_name
        self.number_of_levels = self.opening_frame.win_levels
        self.base_actions_per_level = self.human_actions
        self.grid_size = (64, 64)
        return GameState(raw=self.opening_frame)

    def open_for_play(self):
        with _reset_lock:
            # The SDK uses this variable when opening local games as well
            # as on retries. A fresh game must register as a new play.
            previous = os.environ.pop("ONLY_RESET_LEVELS", None)
            try:
                initial = super()._start_game(self._scheduled_session)
            except Exception:
                if previous is not None:
                    os.environ["ONLY_RESET_LEVELS"] = previous
                raise
        run = self.game_run
        if (self.game_id, self.number_of_levels) != (run.game_id, run.number_of_levels):
            raise RuntimeError(f"{self.env_name} changed since its availability check")
        run.base_actions_per_level = self.base_actions_per_level
        self._current_state = initial
        if run.record_intermediate_states:
            run.intermediate_states[0] = initial
        self.begin_timing()

    def begin_timing(self):
        self.game_run.started_at = datetime.now()
        self.game_run.started_at_monotonic = time.monotonic()

    def _execute_action(self, action):
        if action.id == GameAction.RESET:
            with _reset_lock:
                return super()._execute_action(action)
        return super()._execute_action(action)

    def finish_game(self, generated_tokens=0, uncached_input_tokens=0):
        super().finish_game(generated_tokens, uncached_input_tokens)
        callback = self.on_finished
        if callback is not None:
            self.on_finished = None
            callback(self.game_run)
