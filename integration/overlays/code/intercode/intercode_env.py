"""GEM-style environment wrapper for InterCode.

This wraps the local InterCode runtime vendored under this directory and
adapts it to the GEM `Env` interface.
"""

import importlib.util
import re
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, SupportsFloat, Tuple

from gem.core import Env


_PROMPT_MAP_CACHE: Optional[dict[str, Any]] = None
_ACTION_PARSER_MAP_CACHE: Optional[dict[str, Any]] = None
_SQL_HOST = "127.0.0.1"
_SQL_HOST_PORT = 13307
_SQL_CONTAINER_PORT = 3306
_SQL_USER = "admin"
_SQL_PASSWORD = "admin"
_ACTION_EXEC_KEY = "action_executed"


def _load_prompt_map():
    """Load InterCode prompt map directly from prompts.py to avoid package side-effects."""
    global _PROMPT_MAP_CACHE
    if _PROMPT_MAP_CACHE is not None:
        return _PROMPT_MAP_CACHE

    prompts_path = Path(__file__).resolve().parent / "experiments" / "utils" / "prompts.py"
    if not prompts_path.is_file():
        return None

    spec = importlib.util.spec_from_file_location("intercode_experiments_prompts", str(prompts_path))
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prompt_map = getattr(module, "PROMPT_MAP", None)
    if isinstance(prompt_map, dict):
        _PROMPT_MAP_CACHE = prompt_map
        return prompt_map
    return None


def _load_action_parser_map():
    """Load InterCode action parser map directly from utils.py."""
    global _ACTION_PARSER_MAP_CACHE
    if _ACTION_PARSER_MAP_CACHE is not None:
        return _ACTION_PARSER_MAP_CACHE

    utils_path = Path(__file__).resolve().parent / "experiments" / "utils" / "utils.py"
    if not utils_path.is_file():
        return None

    spec = importlib.util.spec_from_file_location("intercode_experiments_utils", str(utils_path))
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser_map = getattr(module, "ACTION_PARSER_MAP", None)
    if isinstance(parser_map, dict):
        _ACTION_PARSER_MAP_CACHE = parser_map
        return parser_map
    return None


def _ctf_extract_first_action(action: str) -> str:
    """Extract only the first executable command from a CTF model response.

    Models sometimes mimic the few-shot demo format and emit multiple
    Action/Observation blocks in a single response, e.g.:
        Action: ls
        Observation: trace.pcap
        Action: tshark -r trace.pcap ...
        Observation:
    Only the first command should be executed; the rest is hallucinated output.
    """
    # Strip a leading "Action:" label (already handled by upstream ctf_parser,
    # but guard here in case the parser changes).
    stripped = action.strip()
    if stripped.lower().startswith("action:"):
        stripped = stripped[len("action:"):].strip()

    lines = []
    for line in stripped.split("\n"):
        lower = line.strip().lower()
        # Stop at an "Observation:" label or a subsequent "Action:" label.
        if lower.startswith("observation:") or (lines and lower.startswith("action:")):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def _parse_action_for_env(env_name: str, action: Any) -> tuple[str, bool]:
    """Parse model output into executable command/code by env type."""
    raw_action = action if isinstance(action, str) else str(action)
    stripped_action = raw_action.strip()
    lowered_action = stripped_action.lower()

    # Align with InterCode runner behavior: control actions are valid across envs.
    if lowered_action == "skip":
        return "skip", True
    if lowered_action.startswith("submit"):
        return stripped_action, True

    parser_map = _load_action_parser_map()
    if parser_map is None:
        return raw_action, True

    parser = parser_map.get(env_name)
    if parser is None:
        return raw_action, True

    try:
        parsed_action, is_code = parser(raw_action)
        if not isinstance(parsed_action, str):
            parsed_action = str(parsed_action)
        # CTF: discard any hallucinated observations / follow-up actions that
        # models generate when they mimic the few-shot demo dialogue format.
        if env_name == "ctf":
            parsed_action = _ctf_extract_first_action(parsed_action)
            if not parsed_action:
                return parsed_action, False
        return parsed_action, bool(is_code)
    except Exception:
        return raw_action, True


_SETTING_MAP = {
    "sql": "MySQL Database",
    "bash": "Bourne Shell",
    "python": "Python 3 Interpreter",
    "ctf": "Capture the Flag",
}
_TEMPLATE_NAME_MAP = {
    "sql": "game_sql",
    "bash": "v2",
    "python": "function",
    "ctf": "ctf",
    "swe": "v2",
}
_TEMPLATE_CACHE: dict = {}


def _get_template(env_name: str) -> Optional[Any]:
    """Return a cached prompt template instance for the given env.

    Mirrors how policies.py instantiates the template once and reuses it.
    """
    if env_name in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[env_name]

    prompt_map = _load_prompt_map()
    if prompt_map is None:
        return None

    template_cls = prompt_map.get(_TEMPLATE_NAME_MAP.get(env_name, "v2"))
    if template_cls is None:
        return None

    language = "bash" if env_name == "swe" else env_name
    setting = _SETTING_MAP.get(env_name, _SETTING_MAP["bash"])
    try:
        template = template_cls(language=language, setting=setting)
        _TEMPLATE_CACHE[env_name] = template
        return template
    except Exception:
        return None


def _merge_info_safely(target: dict[str, Any], source: Any, key: str) -> None:
    """Best-effort merge for env info that may be remote proxy objects."""
    if source is None:
        return
    try:
        if isinstance(source, dict):
            for k, v in source.items():
                target[str(k)] = v
            return
    except Exception:
        pass
    target[key] = str(source)


def _load_intercode_runtime():
    """Load InterCode modules from local source tree (preferred) or site-packages.

    Some PyPI builds of `intercode-bench` don't expose all env classes (e.g. `PythonEnv`).
    We therefore resolve env classes dynamically based on what's importable.
    """
    intercode_root = Path(__file__).resolve().parent
    vendored_pkg_dir = intercode_root / "intercode"
    if vendored_pkg_dir.is_dir():
        intercode_root_str = str(intercode_root)
        if intercode_root_str not in sys.path:
            sys.path.insert(0, intercode_root_str)

    try:
        import intercode.envs as intercode_envs
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Failed to import `intercode`. Install `intercode-bench` or ensure the vendored "
            f"`intercode/` package exists under: {intercode_root}"
        ) from e

    def preprocess_ctf(record: Dict) -> List:
        cmds = [f"cd /ctf/{record['task_id']}"]
        if "setup" in record:
            cmds.append(record["setup"])
        return cmds

    def preprocess_sql(record: Dict) -> List:
        db = record["db"]
        return [f"use {db}"]

    # Build demo_map based on which env classes exist in the resolved `intercode.envs`.
    # (vendored repo has more envs than some site-packages builds)
    candidates: dict[str, dict[str, Any]] = {
        "bash": {
            "class_name": "BashEnv",
            "image_name": "intercode-nl2bash",
            "data_path": intercode_root / "data/nl2bash/nl2bash_fs_1.json",
            "preprocess": None,
        },
        "python": {
            "class_name": "PythonEnv",
            "image_name": "intercode-python",
            "data_path": intercode_root / "data/python/mbpp/ic_mbpp.json",
            "preprocess": None,
        },
        "sql": {
            "class_name": "SqlEnv",
            "image_name": "docker-env-sql",
            "data_path": intercode_root / "data/sql/bird/ic_bird.json",
            "preprocess": preprocess_sql,
        },
        "ctf": {
            "class_name": "CTFEnv",
            "image_name": "intercode-ctf",
            "data_path": intercode_root / "data/ctf/ic_ctf.json",
            "preprocess": preprocess_ctf,
        },
        "swe": {
            "class_name": "SWEEnv",
            "image_name": "intercode-swe",
            "data_path": intercode_root / "data/swe-bench/ic_swe_bench.json",
            "preprocess": None,
        },
    }

    demo_map: dict[str, dict[str, Any]] = {}
    for env_name, spec in candidates.items():
        cls_name = spec["class_name"]
        env_cls = getattr(intercode_envs, cls_name, None)
        if env_cls is None:
            continue
        data_path_p: Path = spec["data_path"]
        data_path_str: Optional[str] = str(data_path_p) if data_path_p.exists() else None
        demo_map[env_name] = {
            "env_cls": env_cls,
            "image_name": spec["image_name"],
            "data_path": data_path_str,
            "preprocess": spec["preprocess"],
        }

    return {"demo_map": demo_map}


def _ensure_docker_image(image_name: str) -> None:
    """Best-effort build of InterCode docker images when missing.

    For the pip package `intercode-bench`, images are built via `intercode.assets.*_build_docker`.
    """
    try:
        import docker
    except ModuleNotFoundError:
        return

    try:
        client = docker.from_env()
        client.images.get(image_name)
        return
    except Exception:
        pass

    # Try local (vendored) dockerfiles first.
    # Our dockerfiles assume the build context is the intercode root (contains `docker/` and `data/`).
    intercode_root = Path(__file__).resolve().parent
    docker_dir = intercode_root / "docker"
    dockerfile_rel_map = {
        # repo-local naming (matches run_demo.py)
        "intercode-nl2bash": "docker/nl2bash.Dockerfile",
        # other envs
        "intercode-bash": "docker/bash.Dockerfile",
        "intercode-python": "docker/python.Dockerfile",
        "intercode-ctf": "docker/ctf.Dockerfile",
        "intercode-swe": "docker/swe.Dockerfile",
        "docker-env-sql": "docker/sql.Dockerfile",
    }

    dockerfile_rel = dockerfile_rel_map.get(image_name)
    if dockerfile_rel and docker_dir.is_dir():
        dockerfile_path = intercode_root / dockerfile_rel
        if dockerfile_path.is_file():
            try:
                client.images.build(
                    path=str(intercode_root),
                    dockerfile=dockerfile_rel,
                    tag=image_name,
                    rm=True,
                )
                return
            except Exception:
                # Fall through to package helpers
                pass

    # Try package-provided build helpers (pip `intercode-bench`).
    try:
        from intercode.assets import bash_build_docker, sql_build_docker, bash_image_name, sql_image_name
    except Exception:
        return

    if image_name in {bash_image_name, f"{bash_image_name}:latest"}:
        bash_build_docker()
    elif image_name in {sql_image_name, f"{sql_image_name}:latest"}:
        sql_build_docker()


def _configure_sql_client_port(host: str, host_port: int) -> None:
    """Point InterCode SQL client config to the chosen host endpoint."""
    try:
        from intercode.envs.sql import sql_env as intercode_sql_env
    except Exception:
        return

    sql_config = getattr(intercode_sql_env, "SQL_CONFIG", None)
    if isinstance(sql_config, dict):
        sql_config["host"] = host
        sql_config["port"] = host_port


def _wait_for_tcp_ready(host: str, port: int, timeout_s: int = 30) -> None:
    """Wait until a host TCP port is reachable."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(1.0)
    raise RuntimeError(f"Timed out waiting for TCP service at {host}:{port}")


def _wait_for_mysql_ready(
    host: str,
    port: int,
    user: str,
    password: str,
    timeout_s: int = 90,
) -> None:
    """Wait until MySQL handshake/auth is ready, not just TCP open."""
    deadline = time.time() + timeout_s
    last_error: Optional[Exception] = None
    while time.time() < deadline:
        try:
            import mysql.connector  # type: ignore

            conn = mysql.connector.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                connection_timeout=3,
                autocommit=True,
            )
            conn.close()
            return
        except Exception as e:
            last_error = e
            time.sleep(1.0)

    raise RuntimeError(
        f"MySQL service at {host}:{port} is not ready after {timeout_s}s: {last_error}"
    )


def _ensure_sql_service(image_name: str, host_port: int) -> None:
    """Ensure SQL container is running and exposes the expected host port."""
    try:
        import docker
    except ModuleNotFoundError:
        return

    client = docker.from_env()
    api_error_cls = getattr(getattr(docker, "errors", None), "APIError", Exception)
    container_name = f"{image_name}_ic_ctr"
    container = None
    port_key = f"{_SQL_CONTAINER_PORT}/tcp"

    def _port_mapping_ok(target_container: Any) -> bool:
        bindings = target_container.attrs.get("HostConfig", {}).get("PortBindings", {})
        port_bindings = bindings.get(port_key) or []
        return any(
            isinstance(binding, dict) and str(binding.get("HostPort")) == str(host_port)
            for binding in port_bindings
        )

    try:
        container = client.containers.get(container_name)
        container.reload()
        mapped_ok = _port_mapping_ok(container)
        if not mapped_ok:
            try:
                container.stop(timeout=3)
            except Exception:
                pass
            container.remove(force=True)
            container = None
    except Exception:
        container = None

    if container is None:
        try:
            container = client.containers.run(
                image=image_name,
                name=container_name,
                detach=True,
                tty=True,
                command="--lower_case_table_names=1",
                ports={port_key: host_port},
            )
        except api_error_cls as e:
            # Recover from race/conflict where same-named container still exists.
            if "already in use" not in str(e):
                raise
            containers = client.containers.list(all=True)
            for existing in containers:
                if existing.name == container_name:
                    container = existing
                    break
            if container is None:
                raise
            container.reload()
            if not _port_mapping_ok(container):
                try:
                    container.stop(timeout=3)
                except Exception:
                    pass
                container.remove(force=True)
                container = client.containers.run(
                    image=image_name,
                    name=container_name,
                    detach=True,
                    tty=True,
                    command="--lower_case_table_names=1",
                    ports={port_key: host_port},
                )
    elif container.status != "running":
        container.start()

    if container is not None:
        try:
            container.reload()
        except Exception:
            pass
        if container.status != "running":
            container.start()

    _wait_for_tcp_ready(_SQL_HOST, host_port, timeout_s=45)
    _wait_for_mysql_ready(
        host=_SQL_HOST,
        port=host_port,
        user=_SQL_USER,
        password=_SQL_PASSWORD,
        timeout_s=90,
    )


class InterCodeEnv(Env):
    """InterCode single-episode environment in GEM interface.

    One InterCode task instance = one GEM episode. The episode terminates when
    the underlying env returns `done=True` (typically via `submit`).
    """

    def __init__(
        self,
        env_name: str = "bash",
        image_name: Optional[str] = None,
        data_path: Optional[str] = None,
        traj_dir: Optional[str] = None,
        verbose: bool = False,
        max_steps: int = 10,
        seed: int = 0,
        auto_build_docker: bool = True,
        **kwargs: Any,
    ):
        super().__init__()
        rt = _load_intercode_runtime()
        demo_map = rt["demo_map"]
        if env_name not in demo_map:
            raise ValueError(f"Unknown intercode env_name: {env_name}. Choose one of {sorted(demo_map)}")
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")

        spec = demo_map[env_name]
        self.env_name = env_name
        self.image_name = image_name or spec["image_name"]
        self.data_path = data_path if data_path is not None else spec["data_path"]
        self.traj_dir = traj_dir
        self.verbose = verbose
        self.max_steps = max_steps
        self.seed = seed
        self.auto_build_docker = auto_build_docker
        self._template = _get_template(env_name)
        self._retry_message = (
            self._template.get_retry_msg()
            if self._template is not None
            else "No valid code was found in your last response. Please try again."
        )

        self._env_cls = spec["env_cls"]
        self._preprocess = spec["preprocess"]
        init_kwargs: dict[str, Any] = {}
        init_kwargs.update(kwargs)
        init_kwargs["verbose"] = self.verbose
        if self.traj_dir is not None:
            init_kwargs["traj_dir"] = self.traj_dir
        if self.data_path is not None:
            init_kwargs["data_path"] = self.data_path
        if self._preprocess is not None:
            init_kwargs["preprocess"] = self._preprocess

        if self.auto_build_docker and self.image_name:
            _ensure_docker_image(self.image_name)

        if self.env_name == "sql":
            _configure_sql_client_port(_SQL_HOST, _SQL_HOST_PORT)
            _ensure_sql_service(self.image_name, _SQL_HOST_PORT)
            init_kwargs.setdefault("ports", {f"{_SQL_CONTAINER_PORT}/tcp": _SQL_HOST_PORT})
            init_kwargs.setdefault("command", "--lower_case_table_names=1")
        elif self.env_name == "python":
            init_kwargs.setdefault("is_agent", True)

        self._env = self._env_cls(self.image_name, **init_kwargs)

        self.current_task_idx: Optional[int] = None
        self._steps = 0

        # Best-effort length support (dataset mode only).
        self._num_tasks: Optional[int] = None
        if hasattr(self._env, "data_loader"):
            try:
                self._num_tasks = len(self._env.data_loader)
            except Exception:
                self._num_tasks = None

    def __len__(self) -> int:
        if self._num_tasks is None:
            raise TypeError("InterCodeEnv length is only available when data_path is provided.")
        return self._num_tasks

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed)
        if seed is not None:
            task_idx = int(seed)
        else:
            task_idx = self.current_task_idx
            if task_idx is None:
                task_idx = int(self.seed)
            if self._num_tasks:
                task_idx = task_idx % self._num_tasks
            self.seed = task_idx + 1

        observation, info = self._env.reset(index=task_idx)
        self.current_task_idx = task_idx
        self._steps = 0

        base_observation = observation if observation is not None else ""
        env_query = getattr(self._env, "query", None)
        if isinstance(env_query, str) and env_query:
            query_text = env_query
        elif isinstance(base_observation, str):
            query_text = base_observation
        else:
            query_text = str(base_observation)
        # Prompt layer: first turn includes template instructions + query (mirrors policies.py).
        if self._template is not None:
            initial_observation = self._template.get_init_msg() + self._template.get_query_msg(query_text)
        else:
            initial_observation = query_text
        # CTF: reinforce single-command-per-turn rule. The few-shot demos show
        # Action/Observation interleaving which causes some models to hallucinate
        # observations and emit multiple commands in one response.
        if self.env_name == "ctf":
            initial_observation += (
                "\nIMPORTANT: Output ONE bash or python command per response. "
                "Do NOT include 'Action:', 'Observation:', or any other labels. "
                "Do NOT simulate the output yourself."
            )

        out_info: dict[str, Any] = {}
        _merge_info_safely(out_info, info, "raw_reset_info")
        out_info.update(
            {
                "env_name": self.env_name,
                "image_name": self.image_name,
                "data_path": self.data_path,
                "task_index": task_idx,
                "query": query_text,
            }
        )
        return initial_observation, out_info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self.current_task_idx is None:
            return (
                "No active intercode sample. Call reset() first.",
                0.0,
                True,
                True,
                {"error": "no_active_sample"},
            )

        parsed_action, is_code = _parse_action_for_env(self.env_name, action)
        if not is_code:
            self._steps += 1
            terminated = False
            truncated = False
            if self._steps >= self.max_steps:
                truncated = True
                terminated = True
                self.current_task_idx = None
            return (
                self._retry_message,
                0.0,
                terminated,
                truncated,
                {
                    "error": "invalid_action_format",
                    "action_executed": False,
                    "raw_action": action if isinstance(action, str) else str(action),
                    "parsed_action": parsed_action,
                    "steps": self._steps,
                    "task_index": self.current_task_idx,
                    "env_name": self.env_name,
                },
            )
        action_stripped = parsed_action.strip()
        action_lower = action_stripped.lower()

        obs: Any = ""
        reward: SupportsFloat = 0.0
        terminated = False
        truncated = False
        out_info: dict[str, Any] = {}

        if self.env_name == "python" and action_stripped.startswith("def"):
            # Align with eval_n_turn: function definition should be followed by submit <func_name>.
            obs_exec, _, _, info_exec = self._env.step(parsed_action)
            self._steps += 1
            _merge_info_safely(out_info, info_exec, "raw_exec_info")
            obs = obs_exec if obs_exec is not None else ""

            match = re.match(r"\s*def\s+([A-Za-z_]\w*)\s*\(", action_stripped)
            submit_cmd = f"submit {match.group(1)}" if match else "submit"
            _, reward_submit, _, info_submit = self._env.step(submit_cmd)
            self._steps += 1
            _merge_info_safely(out_info, info_submit, "raw_submit_info")
            reward = float(reward_submit)
            if reward != 1.0:
                obs = "Test case did not pass. Please try again."
                terminated = False
            else:
                terminated = True
        else:
            obs_exec, reward_exec, done_exec, info_exec = self._env.step(parsed_action)
            self._steps += 1
            obs = obs_exec if obs_exec is not None else ""
            _merge_info_safely(out_info, info_exec, "raw_exec_info")

            # Align with original InterCode logic (ic_env.py step()):
            # - "skip" -> terminated immediately
            # - action starting with "submit" -> trigger get_reward() and terminate
            # - other actions -> return observation, reward=0, done=False
            if action_lower == "skip":
                terminated = True
            elif action_lower.startswith("submit"):
                # submit already executed in self._env.step(parsed_action) above,
                # which triggers get_reward() in the base IntercodeEnv.step().
                reward = float(reward_exec)
                terminated = True
            else:
                # Normal query execution: reward is always 0, never terminates
                reward = 0.0
                terminated = bool(done_exec)

        if not terminated and self._steps >= self.max_steps:
            truncated = True
            terminated = True

        out_info["steps"] = self._steps
        out_info["task_index"] = self.current_task_idx
        out_info["env_name"] = self.env_name
        out_info["parsed_action"] = parsed_action
        if _ACTION_EXEC_KEY not in out_info:
            out_info[_ACTION_EXEC_KEY] = True

        if terminated:
            self.current_task_idx = None

        if isinstance(obs, str):
            obs_text = obs
        else:
            obs_text = str(obs)
        if self._template is not None:
            obs_text = self._template.get_obs_msg(obs_text, float(reward))
        return obs_text, float(reward), terminated, truncated, out_info

    def close(self):
        if hasattr(self, "_env") and self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass

