"""Add bounded level recovery and the move watchdog to the pinned Tufa session."""

import time
from dataclasses import dataclass

from arcengine import GameAction, GameState
from inference.agent.runtime_state import RUNTIME_STATE_FILENAME
from inference.agent.tool_agent import AnalyzerTurnResult
from inference.framework.solver import HarnessSolver, _HarnessGameSession

from ..durations import format_duration


class TimedAnalyzer:
    def __init__(self, session, analyzer):
        self.session = session
        self.analyzer = analyzer
        self.move_budget = analyzer.move_budget

    @property
    def generated_tokens(self):
        return self.analyzer.generated_tokens

    def refresh_after_reset(self, state_path, payload):
        self.analyzer.refresh_after_reset(state_path, payload)

    def analyze(self, *args, **kwargs):
        session = self.session
        if session.should_stop():
            return AnalyzerTurnResult(step_executed=False)
        self.move_budget.check()
        session.analyzing = True
        try:
            result = self.analyzer.analyze(*args, **kwargs)
        except Exception:
            if not session.runtime_limit_reached():
                raise
            result = AnalyzerTurnResult(step_executed=False)
        finally:
            session.analyzing = False
        if not session.should_stop():
            self.move_budget.check()
        return result


class LevelSession(_HarnessGameSession):
    analyzing = False

    def play(self):
        self.level_attempt_started_at = time.monotonic()
        self.analyzer = TimedAnalyzer(self, self.analyzer)
        super().play()

    def should_stop(self):
        # The response to the final permitted call can still execute a move.
        return super().should_stop() or (self.analyzing and self.analyzer.move_budget.time_expired())

    def _finish_if_needed(self):
        run = self.game.game_run
        if (run is not None and run.state == "playing" and not self.stop_event.is_set()
                and self.runtime_limit_reached()):
            run.solver_note = f"game_time_limit: {format_duration(self.solver.max_runtime_s_per_game)} total gameplay"
        super()._finish_if_needed()

    def _execute_action(self, action, **kwargs):
        if self.analyzing and action.id == GameAction.RESET:
            raise ValueError("RESET is managed by the level recovery budget")
        completed = self.game.current_state.levels_completed
        payload = super()._execute_action(action, **kwargs)
        if action.id == GameAction.RESET:
            self.analyzer.refresh_after_reset(self.state_path, payload)
        else:
            self.analyzer.move_budget.accepted_move()
        if self.game.current_state.levels_completed > completed:
            self.level_attempt_started_at = time.monotonic()
            run = self.game.game_run
            baselines = run.base_actions_per_level
            human_actions = baselines[completed] if baselines else "unavailable"
            partial_rhae = f"{run._compute_final_score():.2f}%" if baselines else "unavailable"
            message = (
                f"{self.solver.label} · {run.game_id} · pass {self.pass_index + 1} · "
                f"cleared level {completed + 1}/{run.number_of_levels} · "
                f"Tufa actions {run.actions_per_level[completed]} (human {human_actions}) · "
                f"partial RHAE {partial_rhae}"
            )
            print(message, flush=True)
        return payload

    def _execute_auto_reset(self):
        before = self.game.current_state.raw
        level = before.levels_completed + 1
        used = self.game.level_retries.get(level, 0)
        limit = self.solver.bounded_recovery
        if used >= limit:
            raise RuntimeError(f"game_over: level {level} exhausted after {used}/{limit} retries")
        elapsed = time.monotonic() - self.level_attempt_started_at
        super()._execute_auto_reset()
        after = self.game.current_state.raw
        if (after.guid != before.guid or after.levels_completed != before.levels_completed
                or after.full_reset or after.state is not GameState.NOT_FINISHED):
            raise RuntimeError(f"game_over: ARC did not restart level {level} in the same game")
        self.level_attempt_started_at = time.monotonic()
        self.game.level_retries[level] = used + 1
        message = (f"{self.game.game_id} · pass {self.pass_index + 1} · level {level} · "
                   f"retry {used + 1}/{limit} · game_over · previous attempt {format_duration(elapsed)}")
        print(message, flush=True)
        with self.transcript_path.open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")


@dataclass
class LevelBudgetSolver(HarnessSolver):
    bounded_recovery: int = 2

    def _play_one(self, game, index, pass_index, local_server=None):
        if self._stop_event.is_set():
            return
        try:
            analyzer = self._make_analyzer(game, index, local_server)
            stem = self._run_stem(game.game_run.game_id, pass_index)
            LevelSession(
                solver=self, game=game, analyzer=analyzer, game_index=index, pass_index=pass_index,
                state_path=self._artifacts_dir() / f"{stem}_{RUNTIME_STATE_FILENAME}",
                transcript_path=self._transcripts_dir() / f"{stem}.txt",
                analysis_html_relpath=f"solver_analysis/{stem}.html", stop_event=self._stop_event,
                viewer_data_path=self._artifacts_dir() / f"{stem}_viewer_data.json",
            ).play()
        except Exception as error:
            self._finish_after_error(game, error)
