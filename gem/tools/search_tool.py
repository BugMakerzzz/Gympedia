# Copyright 2025 AxonRL Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/PeterGriffinJin/Search-R1

import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Tuple

import msgspec
import requests

from gem.tools.base_tool import BaseTool

# Timeout for search request in seconds
TIMEOUT = 5


class SearchTool(BaseTool):
    tool_type = "search"

    def __init__(self, num_workers=1, search_url=None, topk=3, timeout=TIMEOUT):
        super().__init__(num_workers)
        self.search_url = search_url
        self.topk = topk
        self.timeout = timeout
        self._search_url_resolved = self.search_url is not None

    def _parse_action(self, action: str) -> Tuple[str, str, bool]:
        """
        Parse the action string to extract the <search> content and the full matched tag.
        Returns (content, parsed_action, is_valid)
        """
        # only take the first match
        pattern = r"<search>(.*?)</search>"
        match = re.search(pattern, action, re.DOTALL)
        if match:
            parsed_query = match.group(1).strip()
            parsed_action = action[: match.end()]  # including thinking process
            return parsed_query, parsed_action, True
        else:
            return "", "", False

    def _search(self, query: str):
        """
        Perform a search using the configured search_url.
        Returns a formatted string of search results.
        """
        if not self._search_url_resolved:
            self.search_url = self.search_url or os.environ.get("SEARCH_URL")
            self._search_url_resolved = True

        if not self.search_url:
            raise ValueError("search_url must be provided for SearchTool.")

        payload = {"query": query, "topk": self.topk, "return_scores": True}
        try:
            response = requests.post(
                self.search_url,
                data=msgspec.msgpack.encode(payload),
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = msgspec.msgpack.decode(response.content)["result"]
            return self._passages2string(result)
        except Exception as e:
            return f"[SearchTool Error: {e}]"

    def _passages2string(self, result):
        format_reference = ""
        for idx, doc_item in enumerate(result):
            content = doc_item["document"]["contents"]
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        return format_reference

    @staticmethod
    def extract_tag(text: str, tag: str) -> Optional[str]:
        match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
        if not match:
            return None
        return match.group(1).strip()

    @staticmethod
    def extract_all_tags(text: str, tag: str) -> list[str]:
        return [m.strip() for m in re.findall(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)]

    @staticmethod
    def prepare_search_queries(raw_queries: list[str], max_query_chars: int = 180) -> list[str]:
        """Split multiline search blocks into concise independent queries."""
        queries: list[str] = []
        for raw in raw_queries:
            for piece in re.split(r"[\r\n]+", raw):
                q = re.sub(r"\s+", " ", piece).strip()
                if not q:
                    continue
                if len(q) > max_query_chars:
                    q = q[:max_query_chars].rstrip()
                queries.append(q)

        deduped: list[str] = []
        seen = set()
        for q in queries:
            if q in seen:
                continue
            seen.add(q)
            deduped.append(q)
        return deduped

    @staticmethod
    def run_parallel_queries(
        queries: list[str],
        search_fn: Callable[[str], Tuple[bool, str]],
        max_workers: int = 8,
    ) -> list[Tuple[str, bool, str]]:
        def _run_one(query: str) -> Tuple[str, bool, str]:
            if not query:
                return query, False, "Empty <search> query."
            ok, obs = search_fn(query)
            return query, ok, obs

        worker_count = min(max(len(queries), 1), max_workers)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            return list(executor.map(_run_one, queries))

    @staticmethod
    def format_information_blocks(results: list[Tuple[str, bool, str]]) -> str:
        info_blocks = []
        for idx, (query, ok, obs_text) in enumerate(results, start=1):
            status = "ok" if ok else "error"
            info_blocks.append(
                f"[search {idx} | status={status}]\n"
                f"query: {query or '(empty)'}\n"
                f"{obs_text}"
            )
        return "\n\n".join(info_blocks)

    def instruction_string(self) -> str:
        return (
            "You have access to a search engine to help answer questions.\n"
            "- CRITICAL: NEVER generate <information>...</information> blocks. They are RESERVED for environment responses.\n"
            "- After any <search> or <browse> tag, STOP immediately and wait for results."
        )

    def execute_action(self, action: str):
        """
        Execute the parsed action for the SearchTool.

        Args:
            action: The raw action string, typically containing a search query
                within <search>...</search> tags.

        Returns:
            observation: The formatted search result, or an empty string if invalid.
            done: Always False for search tool (search does not terminate the episode).
            valid: True if a valid search query was found and executed, False otherwise.
        """
        parsed_query, parsed_action, is_valid = self._parse_action(action)
        if not is_valid:
            # observation = "No valid search query found. Please provide your query within <search>...</search> tags."
            observation = ""
            valid = False
            has_error = True
        else:
            search_result = self._search(parsed_query)
            observation = search_result
            valid = True
            has_error = "[SearchTool Error:" in search_result
        return valid, has_error, observation, parsed_action
