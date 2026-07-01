import os
import random
import re
import subprocess
import time
from urllib.parse import urlparse, urlunparse
from typing import Any, Optional, SupportsFloat, Tuple

from datasets import load_dataset
import requests

from gem.core import Env
from gem.tools.search_tool import SearchTool
from gem.tools.web_browse_tool import WebBrowseTool


class GAIAEnv(Env):
    """GAIA QA environment with built-in GEM search tool support."""

    def __init__(
        self,
        data_dir: str = "/mnt/userdata/ljc/data/GAIA",
        config_name: str = "2023_level1",
        split: str = "validation",
        question_key: str = "Question",
        answer_key: str = "Final answer",
        max_steps: int = 8,
        search_url: Optional[str] = None,
        search_topk: int = 3,
        search_timeout: int = 5,
        searxng_url: Optional[str] = None,
        searxng_port: int = 18888,
        searxng_dir: str = "/data/ljc/searxng-docker",
        searxng_user: str = "gaia",
        searxng_password: Optional[str] = None,
        searxng_engines: Optional[str] = None,
        auto_start_searxng: bool = True,
        browse_headless: bool = True,
        browse_timeout_ms: int = 30000,
        browse_wait_until: str = "domcontentloaded",
        browse_max_text_chars: int = 6000,
        browse_max_links: int = 10,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.config_name = config_name
        self.split = split
        self.question_key = question_key
        self.answer_key = answer_key
        self.max_steps = max_steps
        self.seed = seed
        self.search_topk = search_topk
        self.search_timeout = search_timeout
        self.searxng_port = int(searxng_port)
        self.searxng_url = searxng_url or f"http://127.0.0.1:{self.searxng_port}/search"
        self.searxng_dir = os.path.expanduser(searxng_dir)
        self.searxng_user = searxng_user
        # Optional basic auth for deployments that enable it.
        self.searxng_password = (
            searxng_password
            if searxng_password is not None
            else os.environ.get("SEARXNG_PASSWORD")
        )
        # When None, follow the default engine selection in SearXNG settings.yml.
        self.searxng_engines = (
            searxng_engines
            if searxng_engines is not None
            else os.environ.get("SEARXNG_ENGINES")
        )
        self.auto_start_searxng = auto_start_searxng

        self.dataset = self._load_dataset()
        self.num_examples = len(self.dataset)
        if self.num_examples == 0:
            raise ValueError("GAIA dataset is empty.")

        self.search_tool = SearchTool(
            search_url=search_url,
            topk=search_topk,
            timeout=search_timeout,
        )
        self.browse_tool = WebBrowseTool(
            headless=browse_headless,
            timeout_ms=browse_timeout_ms,
            wait_until=browse_wait_until,
            max_text_chars=browse_max_text_chars,
            max_links=browse_max_links,
        )

        self._rng = random.Random(seed)
        self._cursor = 0
        self._episode_steps = 0
        self._done = False
        self._current_idx = -1
        self._current_example = None
        self._search_unavailable = False
        self._searxng_ready = False
        self._searxng_last_error = ""

        self._searxng_ready = self._ensure_searxng_ready()

    def _with_auth_in_url(self, url: str) -> str:
        if not self.searxng_password:
            return url
        parsed = urlparse(url)
        if parsed.username or parsed.password:
            return url
        netloc = f"{self.searxng_user}:{self.searxng_password}@{parsed.netloc}"
        return urlunparse(parsed._replace(netloc=netloc))

    def _searxng_auth(self):
        if not self.searxng_password:
            return None
        return (self.searxng_user, self.searxng_password)

    def _load_dataset(self):
        # Prefer local GAIA repo path if provided, otherwise fallback to HF hub.
        if os.path.exists(self.data_dir):
            return load_dataset(self.data_dir, self.config_name, split=self.split)
        return load_dataset("gaia-benchmark/GAIA", self.config_name, split=self.split)

    def _normalize_answer(self, text: str) -> str:
        norm = text.strip().lower()
        norm = re.sub(r"\s+", " ", norm)
        norm = re.sub(r"[\"'`]", "", norm)
        return norm

    def _check_searxng(self) -> bool:
        try:
            resp = requests.get(
                self.searxng_url,
                params={"q": "hello", "format": "json"},
                timeout=3,
                auth=self._searxng_auth(),
            )
            if resp.status_code != 200:
                self._searxng_last_error = (
                    f"SearXNG health check returned status {resp.status_code} for {self.searxng_url}"
                )
                return False
            payload = resp.json()
            ok = isinstance(payload, dict) and "results" in payload
            if not ok:
                self._searxng_last_error = "SearXNG health check response does not contain `results`."
            return ok
        except Exception as e:
            self._searxng_last_error = f"SearXNG health check failed: {e}"
            return False

    def _try_start_searxng(self) -> bool:
        if not self.auto_start_searxng:
            self._searxng_last_error = "auto_start_searxng is disabled."
            return False
        if not os.path.isdir(self.searxng_dir):
            self._searxng_last_error = f"searxng_dir does not exist: {self.searxng_dir}"
            return False

        compose_files = [
            "docker-compose.yml",
            "docker-compose.yaml",
            "compose.yml",
            "compose.yaml",
        ]
        compose_file = None
        for f in compose_files:
            candidate = os.path.join(self.searxng_dir, f)
            if os.path.exists(candidate):
                compose_file = f
                break
        if compose_file is None:
            self._searxng_last_error = (
                f"No compose file found in {self.searxng_dir}. "
                "Expected one of: docker-compose.yml, docker-compose.yaml, compose.yml, compose.yaml."
            )
            return False

        # Ensure container config/port changes are applied on env startup
        # without requiring a manual compose restart.
        cmd = [
            "docker",
            "compose",
            "-f",
            compose_file,
            "up",
            "-d",
            "--force-recreate",
            "--remove-orphans",
        ]
        compose_env = os.environ.copy()
        # Host published port. Keep container internal port from searxng .env/compose defaults.
        compose_env.setdefault("SEARXNG_HOST_PORT", str(self.searxng_port))
        # Support common compose templates that can consume basic auth env vars.
        compose_env.setdefault("SEARXNG_BASIC_AUTH_USER", self.searxng_user)
        compose_env.setdefault("SEARXNG_BASIC_AUTH_PASSWORD", self.searxng_password or "")
        compose_env.setdefault("SEARXNG_URL", self._with_auth_in_url(self.searxng_url))
        try:
            proc = subprocess.run(
                cmd,
                cwd=self.searxng_dir,
                env=compose_env,
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or "").strip()
                stdout = (proc.stdout or "").strip()
                detail = stderr or stdout or f"exit_code={proc.returncode}"
                self._searxng_last_error = f"docker compose up failed: {detail}"
                return False
        except Exception as e:
            self._searxng_last_error = f"Failed to run docker compose: {e}"
            return False

        for _ in range(10):
            if self._check_searxng():
                return True
            time.sleep(1)
        self._searxng_last_error = (
            f"SearXNG did not become healthy after startup. url={self.searxng_url}"
        )
        return False

    def _ensure_searxng_ready(self) -> bool:
        if self._check_searxng():
            return True
        return self._try_start_searxng()

    def _search_with_searxng(self, query: str) -> Tuple[bool, str]:
        try:
            resp = requests.get(
                self.searxng_url,
                params={
                    "q": query,
                    "format": "json",
                    **({"engines": self.searxng_engines} if self.searxng_engines else {}),
                },
                timeout=self.search_timeout,
                auth=self._searxng_auth(),
            )
            resp.raise_for_status()
            payload = resp.json()
            results = payload.get("results", [])
            if not results:
                return True, "No results found."

            passages = []
            for idx, item in enumerate(results[: self.search_topk]):
                title = (item.get("title") or "No title.").strip()
                snippet = (
                    item.get("content")
                    or item.get("snippet")
                    or item.get("description")
                    or "No snippet available."
                )
                url = item.get("url", "")
                suffix = f"\nURL: {url}" if url else ""
                passages.append(f"Doc {idx+1}(Title: {title}) {snippet}{suffix}")
            return True, "\n".join(passages)
        except Exception as e:
            return False, f"[SearXNG Error: {e}]"

    def _is_correct(self, pred: str, gold: Any) -> bool:
        pred_norm = self._normalize_answer(pred)
        if isinstance(gold, list):
            return any(pred_norm == self._normalize_answer(str(g)) for g in gold)
        return pred_norm == self._normalize_answer(str(gold))

    def _build_observation(self) -> str:
        assert self._current_example is not None
        q = str(self._current_example.get(self.question_key, "")).strip()
        file_path = self._current_example.get("file_path")
        task_id = self._current_example.get("task_id", "")
        level = self._current_example.get("Level", "")

        extra_file_hint = ""
        if file_path:
            local_attachment = os.path.join(self.data_dir, str(file_path))
            extra_file_hint = (
                "\nAttachment available for this question:\n"
                f"- relative file_path: {file_path}\n"
                f"- local path (if downloaded): {local_attachment}\n"
            )


        return (
            "You are solving a GAIA QA task.\n"
            f"task_id: {task_id}\n"
            f"level: {level}\n\n"
            f"Question:\n{q}\n"
            f"{extra_file_hint}\n"
            "Use <think> to reason and identify missing knowledge.\n"
            "Provide final answer in <answer> tag only when fully confident."
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        # Always start a new episode in search-enabled mode; degrade only after
        # runtime failures in the current episode.
        self._search_unavailable = False
        self._searxng_ready = self._ensure_searxng_ready()
        if seed is not None:
            self._rng.seed(seed)
            self._current_idx = seed % self.num_examples
        else:
            self._current_idx = self._cursor % self.num_examples
            self._cursor += 1

        self._current_example = self.dataset[self._current_idx]
        self._episode_steps = 0
        self._done = False

        obs = self._build_observation()
        obs = (
            f"{obs}\n\n"
            f"{self.search_tool.instruction_string()}\n\n"
            f"{self.browse_tool.instruction_string()}"
        )
        info = {
            "index": self._current_idx,
            "task_id": self._current_example.get("task_id"),
            "level": self._current_example.get("Level"),
            "split": self.split,
            "use_tool": False,
        }
        return obs, info

    def step(
        self,
        action: str,
    ) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current_example is None:
            raise RuntimeError("Environment is not reset. Call reset() before step().")
        if self._done:
            return (
                "Episode already ended. Please call reset() for a new task.",
                0.0,
                True,
                False,
                {"use_tool": False},
            )

        self._episode_steps += 1
        truncated = self._episode_steps >= self.max_steps

        # Guardrail: <information> blocks are environment-only.
        if "<information>" in action and "</information>" in action:
            observation = (
                "Invalid action format.\n"
                "Do not generate <information>...</information> yourself.\n"
                "Only use <search>...</search>, <browse>...</browse>, or <answer>...</answer>, "
                "then wait for environment feedback."
            )
            return observation, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

        # 1) Tool branch: run one or many SearXNG queries (concurrently).
        search_queries = self.search_tool.prepare_search_queries(
            self.search_tool.extract_all_tags(action, "search")
        )
        if search_queries:
            results = self.search_tool.run_parallel_queries(
                queries=search_queries,
                search_fn=self._search_with_searxng,
                max_workers=8,
            )

            any_success = any(ok for _, ok, _ in results)
            any_failure = any(not ok for _, ok, _ in results)
            self._search_unavailable = not any_success

            joined_info = self.search_tool.format_information_blocks(results)
            if any_success:
                return (
                    f"<information>\n{joined_info}\n</information>",
                    0.0,
                    False,
                    truncated,
                    {
                        "use_tool": True,
                        "tool_type": "search",
                        "tool_error": any_failure,
                        "search_count": len(search_queries),
                        "parsed_action": action,
                        "steps": self._episode_steps,
                    },
                )

            detail = self._searxng_last_error.strip()
            fallback_msg = "Search backend unavailable. Please continue without search and provide <answer>...</answer>."
            error_text = joined_info.strip()
            if detail:
                error_text = f"{error_text}\n{detail}".strip()
            return (
                f"{error_text}\n\n{fallback_msg}".strip(),
                0.0,
                False,
                truncated,
                {
                    "use_tool": False,
                    "tool_type": "search",
                    "tool_error": True,
                    "search_unavailable": True,
                    "search_count": len(search_queries),
                    "parsed_action": action,
                    "steps": self._episode_steps,
                },
            )

        # 2) Browse branch: run one or many webpage browse queries.
        browse_urls = self.browse_tool.extract_all_tags(action, "browse")
        if browse_urls:
            results = SearchTool.run_parallel_queries(
                queries=browse_urls,
                search_fn=lambda url: self._browse_with_tool(url),
                max_workers=1,
            )
            any_success = any(ok for _, ok, _ in results)
            any_failure = any(not ok for _, ok, _ in results)
            joined_info = self._format_tool_information_blocks("browse", results)
            return (
                f"<information>\n{joined_info}\n</information>",
                0.0,
                False,
                truncated,
                {
                    "use_tool": True,
                    "tool_type": "web_browse",
                    "tool_error": any_failure,
                    "browse_count": len(browse_urls),
                    "parsed_action": action,
                    "steps": self._episode_steps,
                    "browse_any_success": any_success,
                },
            )

        # 3) Answer branch: parse <answer>...</answer> and evaluate.
        answer = self.search_tool.extract_tag(action, "answer")
        if answer is not None:
            gold = self._current_example.get(self.answer_key, "")
            is_correct = self._is_correct(answer, gold)
            reward = 1.0 if is_correct else 0.0
            self._done = True
            feedback = (
                "Correct." if is_correct else "Incorrect."
            ) + " Episode finished."
            info = {
                "use_tool": False,
                "is_correct": is_correct,
                "pred_answer": answer,
                "gold_answer": gold,
                "steps": self._episode_steps,
            }
            return feedback, reward, True, False, info

        # 4) Invalid action branch.
        observation = (
            "Invalid action format.\n"
            "Use <search>your query</search>, <browse>https://url</browse>, "
            "or <answer>your final answer</answer>."
        )
        if truncated:
            observation += "\nMax steps reached; please reset for a new task."
            self._done = True
        return observation, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

    def sample_random_action(self) -> str:
        return "<answer>I don't know</answer>"

    def spawn(self, same_state: bool = False, **kwargs) -> "GAIAEnv":
        new_env = GAIAEnv(
            data_dir=kwargs.get("data_dir", self.data_dir),
            config_name=kwargs.get("config_name", self.config_name),
            split=kwargs.get("split", self.split),
            question_key=kwargs.get("question_key", self.question_key),
            answer_key=kwargs.get("answer_key", self.answer_key),
            max_steps=kwargs.get("max_steps", self.max_steps),
            search_url=kwargs.get("search_url", self.search_tool.search_url),
            search_topk=kwargs.get("search_topk", self.search_tool.topk),
            search_timeout=kwargs.get("search_timeout", self.search_tool.timeout),
            searxng_url=kwargs.get("searxng_url", self.searxng_url),
            searxng_port=kwargs.get("searxng_port", self.searxng_port),
            searxng_dir=kwargs.get("searxng_dir", self.searxng_dir),
            searxng_user=kwargs.get("searxng_user", self.searxng_user),
            searxng_password=kwargs.get("searxng_password", self.searxng_password),
            searxng_engines=kwargs.get("searxng_engines", self.searxng_engines),
            auto_start_searxng=kwargs.get("auto_start_searxng", self.auto_start_searxng),
            browse_headless=kwargs.get("browse_headless", self.browse_tool.headless),
            browse_timeout_ms=kwargs.get("browse_timeout_ms", self.browse_tool.timeout_ms),
            browse_wait_until=kwargs.get("browse_wait_until", self.browse_tool.wait_until),
            browse_max_text_chars=kwargs.get("browse_max_text_chars", self.browse_tool.max_text_chars),
            browse_max_links=kwargs.get("browse_max_links", self.browse_tool.max_links),
            seed=kwargs.get("seed", self.seed),
        )
        if same_state:
            new_env._cursor = self._cursor
            new_env._episode_steps = self._episode_steps
            new_env._done = self._done
            new_env._current_idx = self._current_idx
            new_env._current_example = self._current_example
        return new_env

    @staticmethod
    def _format_tool_information_blocks(
        tool_name: str, results: list[Tuple[str, bool, str]]
    ) -> str:
        info_blocks = []
        for idx, (query, ok, obs_text) in enumerate(results, start=1):
            status = "ok" if ok else "error"
            info_blocks.append(
                f"[{tool_name} {idx} | status={status}]\n"
                f"query: {query or '(empty)'}\n"
                f"{obs_text}"
            )
        return "\n\n".join(info_blocks)

    def _browse_with_tool(self, url: str) -> Tuple[bool, str]:
        _, has_error, observation, _ = self.browse_tool.execute_action(
            f"<browse>{url}</browse>"
        )
        return (not has_error), observation

    def close(self):
        if hasattr(self.browse_tool, "close"):
            self.browse_tool.close()
