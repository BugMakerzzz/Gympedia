"""
Humanity's Last Exam (HLE)
A multi-modal benchmark at the frontier of human knowledge.
🌐 https://lastexam.ai | 🤗 https://huggingface.co/datasets/cais/hle

This wraps HLE into the standard GEM environment interface (same shape as
gaia_env / simpleqa_env / browsecomp), exposing SearXNG search and a web
browse tool, and grading the final answer with an LLM judge using HLE's
official judge prompt.
"""

import os
import random
import re
import subprocess
import time
from types import SimpleNamespace
from typing import Any, Optional, SupportsFloat, Tuple
from urllib.parse import urlparse, urlunparse

import requests
from datasets import load_dataset

from gem.core import Env
from gem.tools.search_tool import SearchTool
from gem.tools.web_browse_tool import WebBrowseTool
from gem.utils.model import Model

# from: https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_model_predictions.py
QUERY_TEMPLATE = """
{Question}

Your response should be in the following format:
Explanation: {{your explanation for your final answer}}
Exact Answer: {{your succinct, final answer}}
Confidence: {{your confidence score between 0% and 100% for your answer}}
""".strip()

# from: https://github.com/centerforaisafety/hle/blob/main/hle_eval/run_judge_results.py
GRADER_TEMPLATE = """
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0|%| and 100|%| from [response]. Put 100 if there is no confidence score available.
""".strip()


class HLEEnv(Env):
    """Humanity's Last Exam environment with optional search/browse + LLM judge grading."""

    def __init__(
        self,
        data_dir: str = "/mnt/userdata/ljc/data/hle",
        split: str = "test",
        question_key: str = "question",
        answer_key: str = "answer",
        image_key: str = "image",
        category_key: str = "category",
        answer_type_key: str = "answer_type",
        text_only: bool = False,
        max_steps: int = 8,
        grader_model: Optional[Any] = None,
        grader_model_name: str = "gpt-4o",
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
    ):
        super().__init__()
        self.data_dir = data_dir
        self.split = split
        self.question_key = question_key
        self.answer_key = answer_key
        self.image_key = image_key
        self.category_key = category_key
        self.answer_type_key = answer_type_key
        self.text_only = text_only
        self.max_steps = max_steps
        self.grader_model_name = grader_model_name
        self.grader_model = grader_model or self._build_default_grader_model()
        self.seed = seed

        self.search_topk = search_topk
        self.search_timeout = search_timeout
        self.searxng_port = int(searxng_port)
        self.searxng_url = searxng_url or f"http://127.0.0.1:{self.searxng_port}/search"
        self.searxng_dir = os.path.expanduser(searxng_dir)
        self.searxng_user = searxng_user
        self.searxng_password = (
            searxng_password
            if searxng_password is not None
            else os.environ.get("SEARXNG_PASSWORD")
        )
        self.searxng_engines = (
            searxng_engines
            if searxng_engines is not None
            else os.environ.get("SEARXNG_ENGINES")
        )
        self.auto_start_searxng = auto_start_searxng

        self.dataset = self._load_dataset()
        self.num_examples = len(self.dataset)
        if self.num_examples == 0:
            raise ValueError("HLE dataset is empty.")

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
        self._current_example: Optional[dict[str, Any]] = None
        self._search_unavailable = False
        self._searxng_ready = False
        self._searxng_last_error = ""

        self._searxng_ready = self._ensure_searxng_ready()

    def _load_dataset(self):
        # HLE is distributed as a HF dataset (cais/hle); keep local path support.
        if os.path.exists(self.data_dir):
            ds = load_dataset(self.data_dir, split=self.split)
        else:
            ds = load_dataset("cais/hle", split=self.split)
        # Optionally drop multi-modal questions for a text-only setup.
        if self.text_only and self.image_key in ds.column_names:
            ds = ds.filter(lambda ex: not (ex.get(self.image_key) or ""))
        return ds

    def _build_default_grader_model(self) -> Any:
        return Model(
            config=SimpleNamespace(
                model_name=self.grader_model_name,
                temperature=0.0,
                max_tokens=2048,
                seed=42,
            )
        )

    def _query_grader_model(self, grader_prompt: str) -> str:
        # Compatible with both SamplerBase-like grader and gem.utils.model.Model.
        if hasattr(self.grader_model, "_pack_message") and callable(self.grader_model):
            prompt_messages = [
                self.grader_model._pack_message(content=grader_prompt, role="user")
            ]
            sampler_response = self.grader_model(prompt_messages)
            return getattr(sampler_response, "response_text", "") or ""

        if hasattr(self.grader_model, "generate"):
            prompt_messages = [{"role": "user", "content": grader_prompt}]
            return self.grader_model.generate(prompt_messages) or ""

        return ""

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
        for compose_candidate in compose_files:
            candidate = os.path.join(self.searxng_dir, compose_candidate)
            if os.path.exists(candidate):
                compose_file = compose_candidate
                break
        if compose_file is None:
            self._searxng_last_error = (
                f"No compose file found in {self.searxng_dir}. "
                "Expected one of: docker-compose.yml, docker-compose.yaml, compose.yml, compose.yaml."
            )
            return False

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
        compose_env.setdefault("SEARXNG_HOST_PORT", str(self.searxng_port))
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

    def grade_sample(self, question: str, correct_answer: str, response: str) -> str:
        grader_prompt = GRADER_TEMPLATE.format(
            question=question,
            correct_answer=correct_answer,
            response=response,
        )
        grading_response = self._query_grader_model(grader_prompt)
        match = re.search(r"correct:\s*(yes|no)", grading_response, re.IGNORECASE)
        return (match.group(1).lower() if match else "no").strip()

    def _build_observation(self) -> str:
        assert self._current_example is not None
        q = str(self._current_example.get(self.question_key, "") or "").strip()
        category = str(self._current_example.get(self.category_key, "") or "").strip()
        answer_type = str(self._current_example.get(self.answer_type_key, "") or "").strip()
        has_image = bool(self._current_example.get(self.image_key) or "")

        header = "You are solving a Humanity's Last Exam (HLE) task."
        meta = []
        if category:
            meta.append(f"category: {category}")
        if answer_type:
            meta.append(f"answer_type: {answer_type}")
        meta_str = ("\n" + " | ".join(meta)) if meta else ""

        image_hint = (
            "\n\n[Note] This question includes an image that is not rendered here. "
            "Use search/browse and reasoning over the textual description as needed."
            if has_image
            else ""
        )

        return (
            f"{header}{meta_str}\n\n"
            f"{QUERY_TEMPLATE.format(Question=q)}"
            f"{image_hint}"
        )

    def reset(self, seed: Optional[int] = None) -> Tuple[str, dict[str, Any]]:
        super().reset(seed=seed)
        self._search_unavailable = False
        self._searxng_ready = self._ensure_searxng_ready()
        if seed is not None:
            self._rng.seed(seed)
            self._current_idx = seed % self.num_examples
        else:
            self._current_idx = self._cursor % self.num_examples
            self._cursor += 1

        ex = self.dataset[self._current_idx]
        self._current_example = dict(ex) if not isinstance(ex, dict) else ex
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
            "id": self._current_example.get("id"),
            "category": self._current_example.get(self.category_key),
            "answer_type": self._current_example.get(self.answer_type_key),
            "has_image": bool(self._current_example.get(self.image_key) or ""),
            "split": self.split,
            "use_tool": False,
        }
        return obs, info

    def step(self, action: str) -> Tuple[str, SupportsFloat, bool, bool, dict[str, Any]]:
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
                "Only use <search>...</search>, <browse>...</browse>, and then provide a final answer."
            )
            return observation, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

        # Tool branch: run SearXNG queries (concurrently).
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
                        "tool_type": "searxng",
                        "tool_error": any_failure,
                        "search_count": len(search_queries),
                        "steps": self._episode_steps,
                    },
                )

            detail = self._searxng_last_error.strip()
            fallback_msg = "Search backend unavailable. Please continue without search and provide final answer."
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
                    "tool_type": "searxng",
                    "tool_error": True,
                    "search_unavailable": True,
                    "search_count": len(search_queries),
                    "steps": self._episode_steps,
                },
            )

        # Tool branch: run webpage browse queries.
        browse_urls = self.browse_tool.extract_all_tags(action, "browse")
        if browse_urls:
            results = SearchTool.run_parallel_queries(
                queries=browse_urls,
                search_fn=lambda url: self._browse_with_tool(url),
                max_workers=4,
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
                    "steps": self._episode_steps,
                    "browse_any_success": any_success,
                },
            )

        # Answer branch: grade full response with HLE judge.
        question = str(self._current_example.get(self.question_key, "") or "").strip()
        gold = str(self._current_example.get(self.answer_key, "") or "").strip()
        pred = action.strip()
        if pred:
            grade = self.grade_sample(question, gold, pred)
            is_correct = grade == "yes"
            reward = 1.0 if is_correct else 0.0
            self._done = True
            feedback = ("Correct." if is_correct else "Incorrect.") + " Episode finished."
            info = {
                "use_tool": False,
                "is_correct": is_correct,
                "grade": grade,
                "pred_answer": pred,
                "gold_answer": gold,
                "answer_type": self._current_example.get(self.answer_type_key),
                "category": self._current_example.get(self.category_key),
                "steps": self._episode_steps,
            }
            return feedback, reward, True, False, info

        observation = (
            "Invalid action format.\n"
            "Use <search>your query</search>, <browse>https://url</browse>, "
            "or provide your final response."
        )
        if truncated:
            observation += "\nMax steps reached; please reset for a new task."
            self._done = True
        return observation, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

    def sample_random_action(self) -> str:
        return "Exact Answer: I don't know\nConfidence: 0%"

    def spawn(self, same_state: bool = False, **kwargs) -> "HLEEnv":
        new_env = HLEEnv(
            data_dir=kwargs.get("data_dir", self.data_dir),
            split=kwargs.get("split", self.split),
            question_key=kwargs.get("question_key", self.question_key),
            answer_key=kwargs.get("answer_key", self.answer_key),
            image_key=kwargs.get("image_key", self.image_key),
            category_key=kwargs.get("category_key", self.category_key),
            answer_type_key=kwargs.get("answer_type_key", self.answer_type_key),
            text_only=kwargs.get("text_only", self.text_only),
            max_steps=kwargs.get("max_steps", self.max_steps),
            grader_model=kwargs.get("grader_model", self.grader_model),
            grader_model_name=kwargs.get("grader_model_name", self.grader_model_name),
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
