"""
GEM-style environment wrapper for Terminal-Bench evaluation.
Minimal integration built on top of terminal_bench.Harness.

Action/observation format is strictly aligned with the Terminus agent:
  - Observation: raw tmux capture_pane() output (terminal screen text)
  - Action:      CommandBatchResponse JSON string (same schema as Terminus)
  - Initial obs: formatted with the Terminus system prompt template so the
                 caller sees instruction + response_schema + terminal_state
  - Subsequent obs: raw terminal_state only (same as Terminus episode loop)
"""

from __future__ import annotations

import json
import queue
import shutil
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

_CODE_ROOT = Path(__file__).resolve().parent
_TB_ROOT = _CODE_ROOT / "terminal_bench"
if str(_TB_ROOT) not in sys.path:
    sys.path.insert(0, str(_TB_ROOT))

from terminal_bench import BaseAgent, Harness
from terminal_bench.agents.base_agent import AgentResult
from terminal_bench.agents.failure_mode import FailureMode
from terminal_bench.agents.terminus_1 import Command, CommandBatchResponse
from terminal_bench.dataset.dataset import Dataset
from terminal_bench.handlers.trial_handler import Task
from terminal_bench.terminal.tmux_session import TmuxSession

from gem.core import Env

# Sentinel to signal the agent loop to stop
_STOP = object()

# Max bytes for terminal output passed back as observation
_MAX_OBS_BYTES = 10_000

# Registry mapping queue_id -> (action_queue, obs_queue) so Queue objects
# are never passed through Harness agent_kwargs (which gets JSON-serialized
# into the run lock file and fails on non-serializable types).
_QUEUE_REGISTRY: dict[str, tuple[queue.Queue, queue.Queue]] = {}
_QUEUE_REGISTRY_LOCK = threading.Lock()

# Terminus prompt template (mirrors terminal_bench/agents/prompt-templates/terminus.txt)
_PROMPT_TEMPLATE = """\
You are an AI assistant tasked with solving command-line tasks in a Linux environment. \
You will be given a task instruction and the output from previously executed commands. \
Your goal is to solve the task by providing batches of shell commands.

For each response:
1. Analyze the current state based on any terminal output provided
2. Determine the next set of commands needed to make progress
3. Decide if you need to see the output of these commands before proceeding

Instruction:
{instruction}

Your response must be a JSON object that matches this schema:

{response_schema}

Don't include markdown formatting.

Note that you operate directly on the terminal from inside a tmux session. Use tmux \
keystrokes like `C-x` or `Escape` to interactively navigate the terminal. If you would \
like to execute a command that you have written you will need to append a newline \
character to the end of your command.

For example, if you write "ls -la" you will need to append a newline character to the \
end of your command like this: `ls -la\\n`.

One thing to be very careful about is handling interactive sessions like less, vim, or \
git diff. In these cases, you should not wait for the output of the command. Instead, \
you should send the keystrokes to the terminal as if you were typing them.

The current terminal state is:
{terminal_state}"""


def _truncate(text: str, max_bytes: int = _MAX_OBS_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    half = max_bytes // 2
    head = encoded[:half].decode("utf-8", errors="ignore")
    tail = encoded[-half:].decode("utf-8", errors="ignore")
    omitted = len(encoded) - len(head.encode()) - len(tail.encode())
    return f"{head}\n[... {omitted} bytes omitted ...]\n{tail}"


class GEMTerminalBenchAgent(BaseAgent):
    """
    Multi-turn agent bridging Terminal-Bench Harness ↔ TerminalBenchEnv.

    Action/observation contract (strictly aligned with Terminus):
      - The env sends a CommandBatchResponse JSON string via action_queue.
      - The agent executes each Command in the batch exactly as Terminus does
        (respecting is_blocking and timeout_sec).
      - After executing the batch the agent captures the pane with
        capture_pane() and pushes the raw text to obs_queue.
      - The loop ends when CommandBatchResponse.is_task_complete is True,
        _STOP is received, or max_steps is reached.

    Queue protocol:
      action_queue: env  → agent  items are CommandBatchResponse JSON strings,
                                  or the _STOP sentinel.
      obs_queue:    agent → env   items are raw terminal strings (str),
                                  or None when the harness thread exits.

    The very first item pushed to obs_queue is the *formatted initial prompt*
    (instruction + response_schema + terminal_state) so that env.reset() can
    return a ready-to-use observation to the caller.
    """

    @staticmethod
    def name() -> str:
        return "gem-terminal-bench-agent"

    def __init__(
        self,
        queue_id: str | None = None,
        max_steps: int = 50,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if queue_id is not None and queue_id in _QUEUE_REGISTRY:
            with _QUEUE_REGISTRY_LOCK:
                self._action_queue, self._obs_queue = _QUEUE_REGISTRY[queue_id]
        else:
            self._action_queue = queue.Queue()
            self._obs_queue = queue.Queue()
        self._max_steps = max_steps
        self._response_schema = json.dumps(
            CommandBatchResponse.model_json_schema(), indent=2
        )

    # ------------------------------------------------------------------
    # Internal helpers (mirroring Terminus._execute_commands)
    # ------------------------------------------------------------------

    def _execute_commands(
        self,
        commands: list[Command],
        session: TmuxSession,
    ) -> tuple[bool, str]:
        """Execute a batch of Commands exactly as Terminus does.

        Returns (timeout_occurred, terminal_output).
        """
        for command in commands:
            try:
                session.send_keys(
                    command.keystrokes,
                    block=command.is_blocking
                    and not (
                        command.keystrokes.strip().endswith("EOF")
                        or command.keystrokes.strip().endswith("&")
                    ),
                    max_timeout_sec=command.timeout_sec,
                )
            except TimeoutError:
                terminal_state = session.capture_pane()
                timeout_msg = (
                    f"Previous command:\n{command}\n\n"
                    f"The previous command timed out after {command.timeout_sec} seconds\n\n"
                    "It is possible that the command is not yet finished executing. "
                    "If that is the case, then do nothing. It is also possible that "
                    "you have entered an interactive shell and should continue sending "
                    "keystrokes as normal.\n\n"
                    f"Here is the current state of the terminal:\n\n{terminal_state}"
                )
                return True, timeout_msg

        return False, session.capture_pane()

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    def perform_task(
        self,
        instruction: str,
        session: TmuxSession,
        logging_dir: Path | None = None,
    ) -> AgentResult:
        # Build and push the initial formatted prompt (obs for reset())
        initial_terminal_state = session.capture_pane()
        initial_obs = _PROMPT_TEMPLATE.format(
            instruction=instruction,
            response_schema=self._response_schema,
            terminal_state=initial_terminal_state,
        )
        self._obs_queue.put(_truncate(initial_obs))

        for _ in range(self._max_steps):
            item = self._action_queue.get()
            if item is _STOP:
                break

            # Parse the CommandBatchResponse JSON from the env/caller
            try:
                parsed: CommandBatchResponse = CommandBatchResponse.model_validate_json(
                    item
                )
            except Exception:
                # Malformed action: capture current screen and continue
                obs = session.capture_pane()
                self._obs_queue.put(_truncate(obs))
                continue

            _timeout_occurred, terminal_output = self._execute_commands(
                parsed.commands, session
            )

            # Push raw terminal output as the next observation (same as Terminus)
            self._obs_queue.put(_truncate(terminal_output))

            if parsed.is_task_complete:
                break

        return AgentResult(failure_mode=FailureMode.NONE)


class TerminalBenchEnv(Env):
    """
    GEM-style environment for Terminal-Bench with multi-turn interaction.

    Each episode maps to one Terminal-Bench task. The Harness (and its Docker
    container) is started in a background thread during reset(). step() sends
    a CommandBatchResponse JSON action into the running container and returns
    the terminal output as the observation.

    Action format (strictly aligned with Terminus):
        A JSON string conforming to CommandBatchResponse:
        {
            "state_analysis": "...",
            "explanation": "...",
            "commands": [
                {"keystrokes": "ls -la\\n", "is_blocking": true, "timeout_sec": 10}
            ],
            "is_task_complete": false
        }

    Observation format:
        - reset(): formatted Terminus system prompt (instruction + response_schema
                   + initial terminal_state)
        - step():  raw terminal capture_pane() output after executing the commands

    Usage:
        obs, info = env.reset()          # obs contains instruction + schema + terminal
        while True:
            action = model.predict(obs)  # must return CommandBatchResponse JSON
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    """

    def __init__(
        self,
        dataset_path: str | None = None,
        dataset_name: str | None = None,
        dataset_version: str | None = None,
        task_ids: list[str] | None = None,
        n_tasks: int | None = None,
        run_id: str = "gem-terminal-bench",
        output_path: str | None = None,
        no_rebuild: bool = False,
        cleanup: bool = False,
        global_timeout_multiplier: float = 1.0,
        global_agent_timeout_sec: float | None = None,
        global_test_timeout_sec: float | None = None,
        max_steps: int = 50,
    ):
        super().__init__()
        if dataset_path is None and dataset_name is None:
            dataset_path = str(_TB_ROOT / "original-tasks")

        self.dataset_path = Path(dataset_path).resolve() if dataset_path else None
        self.dataset_name = dataset_name
        self.dataset_version = dataset_version
        self.task_ids = task_ids
        self.n_tasks = n_tasks
        self.max_steps = max_steps

        self.run_id = run_id
        self.output_path = (
            Path(output_path).resolve()
            if output_path
            else (_TB_ROOT / "gem-runs").resolve()
        )
        self.output_path.mkdir(parents=True, exist_ok=True)

        self.no_rebuild = no_rebuild
        self.cleanup = cleanup
        self.global_timeout_multiplier = global_timeout_multiplier
        self.global_agent_timeout_sec = global_agent_timeout_sec
        self.global_test_timeout_sec = global_test_timeout_sec

        self.dataset = self._load_dataset()
        self.current_idx = 0
        self.current_task_path: Path | None = None
        self.current_task: Task | None = None

        # Per-episode state
        self._action_queue: queue.Queue | None = None
        self._obs_queue: queue.Queue | None = None
        self._harness_thread: threading.Thread | None = None
        self._harness_result: dict = {}
        self._step_count: int = 0

    def _load_dataset(self) -> Dataset:
        if self.dataset_path is not None:
            return Dataset(
                path=self.dataset_path,
                task_ids=self.task_ids,
                n_tasks=self.n_tasks,
            )
        return Dataset(
            name=self.dataset_name,
            version=self.dataset_version,
            task_ids=self.task_ids,
            n_tasks=self.n_tasks,
        )

    def _task_run_id(self, task_id: str) -> str:
        return f"{self.run_id}-{task_id}"

    def _task_result_path(self, task_id: str) -> Path:
        run_id = self._task_run_id(task_id)
        trial_name = f"{task_id}.1-of-1.{run_id}"
        return self.output_path / run_id / task_id / trial_name / "results.json"

    def _run_harness(
        self,
        task_id: str,
        queue_id: str,
        obs_queue: queue.Queue,
    ) -> None:
        """Run in a background thread. Puts results into self._harness_result."""
        task_run_id = self._task_run_id(task_id)
        run_dir = self.output_path / task_run_id
        if run_dir.exists():
            shutil.rmtree(run_dir)
        try:
            harness = Harness(
                output_path=self.output_path,
                run_id=task_run_id,
                agent_import_path=(
                    "gem.envs.code.terminal_bench.terminalbench_env"
                    ":GEMTerminalBenchAgent"
                ),
                dataset_path=self.dataset_path,
                dataset_name=self.dataset_name,
                dataset_version=self.dataset_version,
                task_ids=[task_id],
                n_tasks=None,
                no_rebuild=self.no_rebuild,
                cleanup=self.cleanup,
                n_concurrent_trials=1,
                n_attempts=1,
                global_timeout_multiplier=self.global_timeout_multiplier,
                global_agent_timeout_sec=self.global_agent_timeout_sec,
                global_test_timeout_sec=self.global_test_timeout_sec,
                agent_kwargs={
                    "queue_id": queue_id,
                    "max_steps": self.max_steps,
                },
            )
            results = harness.run()
            trial = results.results[0] if results.results else None
            self._harness_result = {
                "resolved": bool(trial and trial.is_resolved),
                "trial_result": trial.model_dump() if trial is not None else None,
                "error": None,
            }
        except Exception as e:
            self._harness_result = {
                "resolved": False,
                "trial_result": None,
                "error": str(e),
            }
        finally:
            # Unblock any waiting obs_queue.get() in step()
            obs_queue.put(None)

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict]:
        """Start a new episode.

        Returns:
            observation: Terminus-formatted initial prompt containing the task
                instruction, CommandBatchResponse JSON schema, and the initial
                terminal state.
            info: dict with task_id, task_path, instruction.
        """
        super().reset(seed=seed)
        self._stop_current_episode()

        while self.current_idx < len(self.dataset.tasks):
            task_path = self.dataset.tasks[self.current_idx]
            task_id = task_path.name
            self.current_idx += 1

            if self._task_result_path(task_id).exists():
                continue

            task = Task.from_yaml(task_path / "task.yaml")
            self.current_task_path = task_path
            self.current_task = task
            self._step_count = 0
            self._harness_result = {}

            self._action_queue = queue.Queue()
            self._obs_queue = queue.Queue()
            queue_id = f"{task_id}-{id(self._action_queue)}"
            with _QUEUE_REGISTRY_LOCK:
                _QUEUE_REGISTRY[queue_id] = (self._action_queue, self._obs_queue)
            self._current_queue_id = queue_id
            self._harness_thread = threading.Thread(
                target=self._run_harness,
                args=(task_id, queue_id, self._obs_queue),
                daemon=True,
            )
            self._harness_thread.start()

            # Wait for the agent to push the formatted initial prompt.
            # Poll with timeout so we detect if the harness thread dies
            # (e.g. docker build hangs) instead of blocking forever.
            initial_obs = None
            while self._harness_thread.is_alive():
                try:
                    initial_obs = self._obs_queue.get(timeout=5.0)
                    break
                except queue.Empty:
                    continue
            if initial_obs is None:
                # Thread died before pushing anything
                try:
                    initial_obs = self._obs_queue.get_nowait()
                except queue.Empty:
                    initial_obs = ""
            if initial_obs is None:
                initial_obs = ""

            info = {
                "task_id": task_id,
                "task_path": str(task_path),
                "instruction": task.instruction,
            }
            return initial_obs, info

        return "ALL_DONE", {"completed": True}

    def step(self, action: str, done: bool = False) -> Tuple[str, float, bool, bool, dict]:
        """Execute one action in the terminal.

        Args:
            action: CommandBatchResponse JSON string. Must conform to the schema
                    returned in the initial observation. The harness will execute
                    each command in the batch and return the resulting terminal
                    state as the next observation.
            done:   If True, signals that this is the final step. The harness
                    will run the test suite and return the reward.

        Returns:
            observation: Raw terminal capture_pane() output after executing the
                         commands (or empty string if the harness exited).
            reward:      1.0 if the task is resolved, 0.0 otherwise. Non-zero
                         only on the terminal step.
            terminated:  True when the episode is over (done=True, harness
                         exited, or is_task_complete in the action).
            truncated:   True when max_steps is reached without termination.
            info:        dict with task_id and (on terminal step) resolved,
                         trial_result, error.
        """
        if self.current_task_path is None or self.current_task is None:
            return "No task to evaluate", 0.0, True, True, {"error": "Call reset() first"}

        task_id = self.current_task_path.name
        self._step_count += 1

        # Check if the action itself signals completion
        action_complete = False
        try:
            parsed = CommandBatchResponse.model_validate_json(action)
            action_complete = parsed.is_task_complete
        except Exception:
            pass

        # Send action to the agent thread
        self._action_queue.put(action)

        # Wait for terminal output after execution.
        # Poll with timeout so we detect if the harness thread dies unexpectedly.
        terminal_output = None
        while self._harness_thread is not None and self._harness_thread.is_alive():
            try:
                terminal_output = self._obs_queue.get(timeout=5.0)
                break
            except queue.Empty:
                continue
        if terminal_output is None:
            # Thread died; drain any final item it may have put before exiting
            try:
                terminal_output = self._obs_queue.get_nowait()
            except queue.Empty:
                terminal_output = None

        harness_done = terminal_output is None
        if harness_done:
            terminal_output = ""

        terminated = done or harness_done or action_complete
        truncated = (self._step_count >= self.max_steps) and not terminated

        if terminated or truncated:
            if not harness_done:
                self._action_queue.put(_STOP)
            if self._harness_thread is not None:
                self._harness_thread.join(timeout=300)

            resolved = self._harness_result.get("resolved", False)
            reward = 1.0 if resolved else 0.0
            info = {
                "task_id": task_id,
                "resolved": resolved,
                "trial_result": self._harness_result.get("trial_result"),
                "error": self._harness_result.get("error"),
            }
            self.current_task_path = None
            self.current_task = None
            return terminal_output, reward, terminated, truncated, info

        return terminal_output, 0.0, False, False, {"task_id": task_id}

    def _stop_current_episode(self) -> None:
        """Cleanly stop any running harness thread from a previous episode."""
        if self._action_queue is not None:
            self._action_queue.put(_STOP)
        if self._harness_thread is not None and self._harness_thread.is_alive():
            self._harness_thread.join(timeout=30)
        queue_id = getattr(self, "_current_queue_id", None)
        if queue_id is not None:
            with _QUEUE_REGISTRY_LOCK:
                _QUEUE_REGISTRY.pop(queue_id, None)
            self._current_queue_id = None
        self._action_queue = None
        self._obs_queue = None
        self._harness_thread = None
        self.current_task_path = None
        self.current_task = None

    def close(self):
        self._stop_current_episode()
