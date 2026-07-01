"""
SimpleQA: Measuring short-form factuality in large language models
Authors: Jason Wei, Nguyen Karina, Hyung Won Chung, Yunxin Joy Jiao, Spencer Papay, Amelia Glaese, John Schulman, William Fedus
https://cdn.openai.com/papers/simpleqa.pdf
"""

import ast
import csv
import os
import random
import re
import subprocess
import time
from types import SimpleNamespace
from typing import Any, Optional, SupportsFloat, Tuple
from urllib.parse import urlparse, urlunparse

import requests

from gem.core import Env
from gem.tools.search_tool import SearchTool
from gem.tools.web_browse_tool import WebBrowseTool
from gem.utils.model import Model

GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k". 
    - Predicted answers "120k", "124k", and 115k" are all CORRECT. 
    - Predicted answers "100k" and "113k" are INCORRECT. 
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name. 
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()


CHOICE_LETTERS = ["A", "B", "C"]
CHOICE_STRINGS = ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"]
CHOICE_LETTER_TO_STRING = dict(zip(CHOICE_LETTERS, CHOICE_STRINGS))


class SimpleQAEnv(Env):
    """SimpleQA environment with optional search and LLM-judge grading."""

    def __init__(
        self,
        data_dir: str = "/mnt/userdata/ljc/data/SimpleQA",
        data_file: str = "simple_qa_test_set.csv",
        question_key: str = "problem",
        answer_key: str = "answer",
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
        self.data_file = data_file
        self.question_key = question_key
        self.answer_key = answer_key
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
            raise ValueError("SimpleQA dataset is empty.")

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

    def _build_default_grader_model(self) -> Any:
        # Follow infer.py style model construction.
        return Model(
            config=SimpleNamespace(
                model_name=self.grader_model_name,
                temperature=0.0,
                max_tokens=2048,
                seed=42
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

    def _load_dataset(self) -> list[dict[str, Any]]:
        local_path = os.path.join(self.data_dir, self.data_file)
        if os.path.exists(local_path):
            with open(local_path, "r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))

        remote_url = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"
        resp = requests.get(remote_url, timeout=30)
        resp.raise_for_status()
        lines = resp.content.decode("utf-8", errors="replace").splitlines()
        return list(csv.DictReader(lines))

    def grade_sample(self, question: str, target: str, predicted_answer: str) -> str:
        grader_prompt = GRADER_TEMPLATE.format(
            question=question,
            target=target,
            predicted_answer=predicted_answer,
        )

        grading_response = self._query_grader_model(grader_prompt)
        if not grading_response:
            return self._fallback_grade_letter(question, target, predicted_answer)

        match = re.search(r"(A|B|C)", grading_response)
        return match.group(0) if match else "C"

    def _fallback_grade_letter(self, question: str, target: str, predicted_answer: str) -> str:
        _ = question  # preserve signature parity with grade_sample
        p = predicted_answer.strip()
        if not p:
            return "C"
        p_norm = re.sub(r"\s+", " ", p).strip().lower()
        t_norm = re.sub(r"\s+", " ", target).strip().lower()
        if p_norm == t_norm:
            return "A"
        if p_norm in {"i don't know", "idk", "unknown", "not sure", "cannot answer"}:
            return "C"
        return "B"

    def _extract_predicted_answer(self, action: str) -> Optional[str]:
        tag_answer = self.search_tool.extract_tag(action, "answer")
        if tag_answer is not None:
            return tag_answer.strip()
        exact_match = re.search(r"Exact\s*Answer\s*:\s*(.+)", action, re.IGNORECASE)
        if exact_match:
            return exact_match.group(1).strip()
        return None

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

    def _build_observation(self) -> str:
        assert self._current_example is not None
        question = str(self._current_example.get(self.question_key, "")).strip()

        obs = "You are solving a SimpleQA task.\n\n"

        # Preserve original prompt behavior: ask with raw problem text.
        obs += question
        obs += "Use <think> to reason and identify missing knowledge.\nProvide final answer in <answer> tag only when fully confident."
        return obs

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

        self._current_example = self.dataset[self._current_idx]
        self._episode_steps = 0
        self._done = False

        obs = self._build_observation()
        obs = (
            f"{obs}\n\n"
            f"{self.search_tool.instruction_string()}\n\n"
            f"{self.browse_tool.instruction_string()}"
        )
        info = {"index": self._current_idx, "use_tool": False}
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

        if "<information>" in action and "</information>" in action:
            observation = (
                "Invalid action format.\n"
                "Do not generate <information>...</information> yourself.\n"
                "Only use <search>...</search>, <browse>...</browse>, and final answer content."
            )
            return observation, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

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

        raw_pred = self._extract_predicted_answer(action)
        if raw_pred is not None:
            predicted_for_grader = raw_pred
        else:
            predicted_for_grader = action.strip()

        if predicted_for_grader:
            question = str(self._current_example.get(self.question_key, "")).strip()
            target = str(self._current_example.get(self.answer_key, "")).strip()
            grade_letter = self.grade_sample(question, target, predicted_for_grader)
            is_correct = grade_letter == "A"
            reward = 1.0 if is_correct else 0.0
            self._done = True
            feedback = (
                f"{CHOICE_LETTER_TO_STRING.get(grade_letter, 'NOT_ATTEMPTED')}."
                " Episode finished."
            )
            info = {
                "use_tool": False,
                "is_correct": is_correct,
                "grade_letter": grade_letter,
                "grade_string": CHOICE_LETTER_TO_STRING.get(grade_letter, "NOT_ATTEMPTED"),
                "pred_answer": predicted_for_grader,
                "gold_answer": target,
                "steps": self._episode_steps,
            }
            return feedback, reward, True, False, info

        observation = (
            "Invalid action format.\n"
            "Use <search>your query</search>, <browse>https://url</browse>, "
            "or provide final answer text (or <answer>...</answer>)."
        )
        if truncated:
            observation += "\nMax steps reached; please reset for a new task."
            self._done = True
        return observation, 0.0, False, truncated, {"use_tool": False, "steps": self._episode_steps}

    def sample_random_action(self) -> str:
        return "<answer>I don't know</answer>"

    def spawn(self, same_state: bool = False, **kwargs) -> "SimpleQAEnv":
        new_env = SimpleQAEnv(
            data_dir=kwargs.get("data_dir", self.data_dir),
            data_file=kwargs.get("data_file", self.data_file),
            question_key=kwargs.get("question_key", self.question_key),
            answer_key=kwargs.get("answer_key", self.answer_key),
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
