"""GEM environment for DeepResearch-9K (SIGIR2026 DeepResearch-R1).

DeepResearch-9K (Applied-Machine-Learning-Lab, SIGIR 2026, dataset
``artillerywu/DeepResearch-9K``) is a Search-R1 style search-augmented QA corpus
of multi-hop questions with short gold answers.  This wrapper turns it into an
RL environment with the same ReAct protocol the dataset was built for:

    <think> reasoning </think>
    <search> query </search>            -> env returns <information>...</information>
    ...                                    (repeat as needed)
    <answer> final short answer </answer>

Search is served by the shared SearXNG backend (reused from the SimpleQA /
BrowseComp envs); optional ``<browse>url</browse>`` is also supported.  The
reward is the benchmark's own exact-match scorer (``qa_em.py``, vendored next to
this file): the extracted ``<answer>`` is normalised and compared against the
gold ``final answer``.

reward_mode:
    - ``"em"``      (default): 1.0 if the answer exact-matches the gold, else 0.0.
    - ``"shaped"``  : the official ``compute_score_em`` over the full episode
                      transcript (format bonus + EM score + retrieval bonus),
                      i.e. the reward used for the paper's RL training.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from typing import Any, Optional, SupportsFloat, Tuple
from urllib.parse import urlparse, urlunparse

import requests

from gem.core import Env
from gem.tools.search_tool import SearchTool
from gem.tools.web_browse_tool import WebBrowseTool

from . import qa_em

_REACT_INSTRUCTION = (
    "Answer the given question. You must conduct reasoning inside <think> and "
    "</think> first every time you get new information. After reasoning, if you "
    "find you lack some knowledge, you can call a search engine by <search> query "
    "</search> and it will return the top searched results between <information> "
    "and </information>. You can search as many times as you want. If you find no "
    "further external knowledge needed, you can directly provide the answer inside "
    "<answer> and </answer>, without detailed illustrations. For example, <answer> "
    "Beijing </answer>. Question: {question}\n"
)


class DeepResearch9KEnv(Env):
    """Search-R1 style RL environment over DeepResearch-9K with EM reward."""

    def __init__(
        self,
        data_dir: str = "/data/ljc/data/DeepResearch9K",
        data_file: str = "train.jsonl",
        question_key: str = "question",
        answer_key: str = "final_answer",
        reward_mode: str = "em",
        max_steps: int = 8,
        num_examples: Optional[int] = None,
        difficulty: Optional[int] = None,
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
        browse_timeout_ms: int = 10000,
        browse_wait_until: str = "domcontentloaded",
        browse_max_text_chars: int = 6000,
        browse_max_links: int = 10,
        seed: Optional[int] = None,
        **_,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.data_file = data_file
        self.question_key = question_key
        self.answer_key = answer_key
        if reward_mode not in ("em", "shaped"):
            raise ValueError("reward_mode must be 'em' or 'shaped'")
        self.reward_mode = reward_mode
        self.max_steps = max_steps
        self.difficulty = difficulty
        self.seed = seed

        self.search_topk = search_topk
        self.search_timeout = search_timeout
        self.searxng_port = int(searxng_port)
        self.searxng_url = searxng_url or f"http://127.0.0.1:{self.searxng_port}/search"
        self.searxng_dir = os.path.expanduser(searxng_dir)
        self.searxng_user = searxng_user
        self.searxng_password = (
            searxng_password if searxng_password is not None
            else os.environ.get("SEARXNG_PASSWORD")
        )
        self.searxng_engines = (
            searxng_engines if searxng_engines is not None
            else os.environ.get("SEARXNG_ENGINES")
        )
        self.auto_start_searxng = auto_start_searxng

        self.dataset = self._load_dataset()
        if difficulty is not None:
            self.dataset = [d for d in self.dataset if int(d.get("difficulty", -1)) == int(difficulty)]
        if num_examples is not None:
            self.dataset = self.dataset[:num_examples]
        self.num_examples = len(self.dataset)
        if self.num_examples == 0:
            raise ValueError("DeepResearch-9K dataset is empty.")

        self.search_tool = SearchTool(
            search_url=search_url, topk=search_topk, timeout=search_timeout,
        )
        self.browse_tool = WebBrowseTool(
            headless=browse_headless, timeout_ms=browse_timeout_ms,
            wait_until=browse_wait_until, max_text_chars=browse_max_text_chars,
            max_links=browse_max_links,
        )

        self._rng = random.Random(seed)
        self._cursor = 0
        self._episode_steps = 0
        self._done = False
        self._current_idx = -1
        self._current_example: Optional[dict[str, Any]] = None
        self._transcript = ""
        self._searxng_last_error = ""
        self._searxng_ready = self._ensure_searxng_ready()

    # ------------------------------------------------------------------ data
    def _load_dataset(self) -> list[dict[str, Any]]:
        path = os.path.join(self.data_dir, self.data_file)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"DeepResearch-9K data file not found: {path}. Prepare it via:\n"
                "  HF_ENDPOINT=https://hf-mirror.com python -c \"from datasets import "
                "load_dataset; ds=load_dataset('artillerywu/DeepResearch-9K')['train']; "
                "import json; open('%s','w').writelines(json.dumps({'question':e['question'],"
                "'difficulty':e['difficulty'],'final_answer':e['final answer'],"
                "'search_trajectory':e['search trajectory']},ensure_ascii=False)+chr(10) for e in ds)\"" % path
            )
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    def __len__(self) -> int:
        return self.num_examples

    def _gold_answers(self) -> list[str]:
        assert self._current_example is not None
        gold = self._current_example.get(self.answer_key, "")
        if isinstance(gold, list):
            return [str(g) for g in gold]
        return [str(gold)]

    # ------------------------------------------------------------- searxng
    def _searxng_auth(self):
        if not self.searxng_password:
            return None
        return (self.searxng_user, self.searxng_password)

    def _with_auth_in_url(self, url: str) -> str:
        if not self.searxng_password:
            return url
        parsed = urlparse(url)
        if parsed.username or parsed.password:
            return url
        netloc = f"{self.searxng_user}:{self.searxng_password}@{parsed.netloc}"
        return urlunparse(parsed._replace(netloc=netloc))

    def _check_searxng(self) -> bool:
        try:
            resp = requests.get(
                self.searxng_url, params={"q": "hello", "format": "json"},
                timeout=3, auth=self._searxng_auth(),
            )
            if resp.status_code != 200:
                self._searxng_last_error = f"SearXNG status {resp.status_code} for {self.searxng_url}"
                return False
            payload = resp.json()
            ok = isinstance(payload, dict) and "results" in payload
            if not ok:
                self._searxng_last_error = "SearXNG response has no `results`."
            return ok
        except Exception as e:
            self._searxng_last_error = f"SearXNG health check failed: {e}"
            return False

    def _try_start_searxng(self) -> bool:
        if not self.auto_start_searxng or not os.path.isdir(self.searxng_dir):
            return False
        compose_file = None
        for c in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"):
            if os.path.exists(os.path.join(self.searxng_dir, c)):
                compose_file = c
                break
        if compose_file is None:
            return False
        cmd = ["docker", "compose", "-f", compose_file, "up", "-d",
               "--force-recreate", "--remove-orphans"]
        env = os.environ.copy()
        env.setdefault("SEARXNG_HOST_PORT", str(self.searxng_port))
        env.setdefault("SEARXNG_BASIC_AUTH_USER", self.searxng_user)
        env.setdefault("SEARXNG_BASIC_AUTH_PASSWORD", self.searxng_password or "")
        env.setdefault("SEARXNG_URL", self._with_auth_in_url(self.searxng_url))
        try:
            proc = subprocess.run(cmd, cwd=self.searxng_dir, env=env, check=False,
                                  capture_output=True, text=True, timeout=120)
            if proc.returncode != 0:
                self._searxng_last_error = f"docker compose up failed: {(proc.stderr or proc.stdout or '').strip()}"
                return False
        except Exception as e:
            self._searxng_last_error = f"Failed to run docker compose: {e}"
            return False
        for _ in range(10):
            if self._check_searxng():
                return True
            time.sleep(1)
        return False

    def _ensure_searxng_ready(self) -> bool:
        if self._check_searxng():
            return True
        return self._try_start_searxng()

    def _search_with_searxng(self, query: str) -> Tuple[bool, str]:
        try:
            resp = requests.get(
                self.searxng_url,
                params={"q": query, "format": "json",
                        **({"engines": self.searxng_engines} if self.searxng_engines else {})},
                timeout=self.search_timeout, auth=self._searxng_auth(),
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            if not results:
                return True, "No results found."
            passages = []
            for idx, item in enumerate(results[: self.search_topk]):
                title = (item.get("title") or "No title.").strip()
                snippet = (item.get("content") or item.get("snippet")
                           or item.get("description") or "No snippet available.")
                url = item.get("url", "")
                suffix = f"\nURL: {url}" if url else ""
                passages.append(f"Doc {idx+1}(Title: {title}) {snippet}{suffix}")
            return True, "\n".join(passages)
        except Exception as e:
            return False, f"[SearXNG Error: {e}]"

    def _browse_with_tool(self, url: str) -> Tuple[bool, str]:
        _, has_error, observation, _ = self.browse_tool.execute_action(f"<browse>{url}</browse>")
        return (not has_error), observation

    @staticmethod
    def _format_tool_information_blocks(tool_name: str, results: list[Tuple[str, bool, str]]) -> str:
        blocks = []
        for idx, (query, ok, obs_text) in enumerate(results, start=1):
            blocks.append(f"[{tool_name} {idx} | status={'ok' if ok else 'error'}]\n"
                          f"query: {query or '(empty)'}\n{obs_text}")
        return "\n\n".join(blocks)

    # ---------------------------------------------------------------- rollout
    def _build_observation(self) -> str:
        assert self._current_example is not None
        question = str(self._current_example.get(self.question_key, "")).strip()
        return _REACT_INSTRUCTION.format(question=question)

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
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
        self._transcript = obs
        info = {
            "task_type": "deepresearch9k",
            "index": self._current_idx,
            "difficulty": self._current_example.get("difficulty"),
            "gold_answer": self._gold_answers(),
            "searxng_ready": self._searxng_ready,
        }
        return obs, info

    def _compute_reward(self, action: str) -> Tuple[float, Optional[str], bool]:
        gold = self._gold_answers()
        answer = qa_em.extract_solution(action)
        if answer is None:
            # tolerate a bare final answer with no tags
            answer = action.strip()
        is_em = qa_em.em_check(answer, gold)
        if self.reward_mode == "shaped":
            solution_str = f"{self._transcript}\n{action}"
            reward = float(qa_em.compute_score_em(solution_str, {"target": gold}))
        else:
            reward = 1.0 if is_em else 0.0
        return reward, answer, is_em

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
        if self._current_example is None:
            raise RuntimeError("Environment is not reset. Call reset() before step().")
        if self._done:
            return ("Episode already ended. Call reset() for a new task.",
                    0.0, True, False, {"use_tool": False})

        self._episode_steps += 1
        truncated = self._episode_steps >= self.max_steps
        self._transcript += f"\n{action}"

        if "<information>" in action and "</information>" in action:
            obs = ("Invalid action format.\nDo not generate <information>...</information> "
                   "yourself. Use <search>...</search>, <browse>...</browse>, or "
                   "<answer>...</answer>.")
            return obs, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

        # 1) search
        search_queries = self.search_tool.prepare_search_queries(
            self.search_tool.extract_all_tags(action, "search")
        )
        if search_queries:
            results = self.search_tool.run_parallel_queries(
                queries=search_queries, search_fn=self._search_with_searxng, max_workers=8,
            )
            any_success = any(ok for _, ok, _ in results)
            any_failure = any(not ok for _, ok, _ in results)
            joined = self.search_tool.format_information_blocks(results)
            if any_success:
                obs = f"<information>\n{joined}\n</information>"
                self._transcript += f"\n{obs}"
                return obs, 0.0, False, truncated, {
                    "use_tool": True, "tool_type": "searxng", "tool_error": any_failure,
                    "search_count": len(search_queries), "steps": self._episode_steps,
                }
            detail = self._searxng_last_error.strip()
            msg = "Search backend unavailable. Continue without search and give your <answer>."
            obs = f"{joined.strip()}\n{detail}\n\n{msg}".strip()
            self._transcript += f"\n{obs}"
            return obs, 0.0, False, truncated, {
                "use_tool": False, "tool_type": "searxng", "tool_error": True,
                "search_unavailable": True, "search_count": len(search_queries),
                "steps": self._episode_steps,
            }

        # 2) browse
        browse_urls = self.browse_tool.extract_all_tags(action, "browse")
        if browse_urls:
            results = SearchTool.run_parallel_queries(
                queries=browse_urls, search_fn=lambda url: self._browse_with_tool(url), max_workers=4,
            )
            any_success = any(ok for _, ok, _ in results)
            any_failure = any(not ok for _, ok, _ in results)
            joined = self._format_tool_information_blocks("browse", results)
            obs = f"<information>\n{joined}\n</information>"
            self._transcript += f"\n{obs}"
            return obs, 0.0, False, truncated, {
                "use_tool": True, "tool_type": "web_browse", "tool_error": any_failure,
                "browse_count": len(browse_urls), "browse_any_success": any_success,
                "steps": self._episode_steps,
            }

        # 3) answer
        has_answer = qa_em.is_valid_sequence(action)
        if has_answer or truncated:
            reward, answer, is_em = self._compute_reward(action)
            self._done = True
            feedback = (f"{'CORRECT' if is_em else 'INCORRECT'}. Episode finished. "
                        f"gold={self._gold_answers()}")
            info = {
                "task_type": "deepresearch9k", "use_tool": False,
                "is_correct": is_em, "reward": reward, "reward_mode": self.reward_mode,
                "pred_answer": answer, "gold_answer": self._gold_answers(),
                "difficulty": self._current_example.get("difficulty"),
                "steps": self._episode_steps,
            }
            return feedback, reward, True, False, info

        obs = ("Invalid action format.\nUse <search>your query</search>, "
               "<browse>https://url</browse>, or give the final answer in "
               "<answer>...</answer>.")
        return obs, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

    def sample_random_action(self) -> str:
        return "<answer>unknown</answer>"

    def spawn(self, same_state: bool = False, **kwargs) -> "DeepResearch9KEnv":
        new_env = DeepResearch9KEnv(
            data_dir=kwargs.get("data_dir", self.data_dir),
            data_file=kwargs.get("data_file", self.data_file),
            question_key=kwargs.get("question_key", self.question_key),
            answer_key=kwargs.get("answer_key", self.answer_key),
            reward_mode=kwargs.get("reward_mode", self.reward_mode),
            max_steps=kwargs.get("max_steps", self.max_steps),
            num_examples=kwargs.get("num_examples", self.num_examples),
            difficulty=kwargs.get("difficulty", self.difficulty),
            search_topk=kwargs.get("search_topk", self.search_topk),
            search_timeout=kwargs.get("search_timeout", self.search_timeout),
            searxng_url=kwargs.get("searxng_url", self.searxng_url),
            searxng_port=kwargs.get("searxng_port", self.searxng_port),
            searxng_dir=kwargs.get("searxng_dir", self.searxng_dir),
            searxng_user=kwargs.get("searxng_user", self.searxng_user),
            searxng_password=kwargs.get("searxng_password", self.searxng_password),
            searxng_engines=kwargs.get("searxng_engines", self.searxng_engines),
            auto_start_searxng=kwargs.get("auto_start_searxng", self.auto_start_searxng),
            seed=kwargs.get("seed", self.seed),
        )
        if same_state:
            new_env._cursor = self._cursor
            new_env._episode_steps = self._episode_steps
            new_env._done = self._done
            new_env._current_idx = self._current_idx
            new_env._current_example = self._current_example
            new_env._transcript = self._transcript
        return new_env

    def close(self):
        if hasattr(self.browse_tool, "close"):
            self.browse_tool.close()
