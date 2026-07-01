import os
import re
import threading
from typing import Optional, Tuple
from urllib.parse import urlparse

from gem.tools.base_tool import BaseTool

TIMEOUT_MS = 30000


class WebBrowseTool(BaseTool):
    tool_type = "web_browse"

    def __init__(
        self,
        num_workers: int = 1,
        headless: bool = True,
        timeout_ms: int = TIMEOUT_MS,
        wait_until: str = "domcontentloaded",
        max_text_chars: int = 6000,
        max_links: int = 10,
        proxy: Optional[str] = None,
    ):
        super().__init__(num_workers=num_workers)
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.wait_until = wait_until
        self.max_text_chars = max_text_chars
        self.max_links = max_links
        # Proxy is resolved from the explicit arg, then env var. No credentials
        # are hardcoded; set BROWSE_PROXY="http://user:pass@host:port" to use one.
        self.proxy = proxy if proxy is not None else os.environ.get("BROWSE_PROXY")

        # Playwright's sync API is bound to the thread that started it, so each
        # worker thread keeps its own browser instance in thread-local storage.
        # This makes concurrent <browse> calls safe (the env runs them in parallel).
        self._local = threading.local()
        self._instances_lock = threading.Lock()
        self._instances: list = []

    def _parse_action(self, action: str) -> Tuple[str, str, bool]:
        pattern = r"<browse>(.*?)</browse>"
        match = re.search(pattern, action, re.DOTALL)
        if not match:
            return "", "", False
        parsed_url = match.group(1).strip()
        parsed_action = action[: match.end()]
        return parsed_url, parsed_action, True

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
    def _normalize_url(url: str) -> str:
        raw = (url or "").strip()
        if not raw:
            return ""
        if "://" not in raw:
            raw = "https://" + raw
        return raw

    @staticmethod
    def _validate_url(url: str) -> Tuple[bool, str]:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False, "Only http/https URLs are supported."
        if not parsed.netloc:
            return False, "URL is missing host."
        return True, ""

    @staticmethod
    def _proxy_config(proxy_url: Optional[str]) -> Optional[dict]:
        """Parse a proxy URL (optionally with credentials) into Playwright config."""
        if not proxy_url:
            return None
        parsed = urlparse(proxy_url)
        if not parsed.hostname:
            return None
        scheme = parsed.scheme or "http"
        server = f"{scheme}://{parsed.hostname}"
        if parsed.port:
            server += f":{parsed.port}"
        config = {"server": server}
        if parsed.username:
            config["username"] = parsed.username
        if parsed.password:
            config["password"] = parsed.password
        return config

    def _ensure_browser(self):
        """Return a Playwright browser context owned by the current thread."""
        context = getattr(self._local, "context", None)
        browser = getattr(self._local, "browser", None)
        if context is not None and browser is not None:
            return context

        # Drop any half-initialized state for this thread before re-launching.
        self._reset_browser()

        try:
            from playwright.sync_api import sync_playwright
        except Exception as e:
            raise RuntimeError(
                "Playwright is not available. Please install with: "
                "`pip install playwright` and run `python -m playwright install chromium`."
            ) from e

        playwright = sync_playwright().start()
        launch_kwargs = {"headless": self.headless}
        proxy_config = self._proxy_config(self.proxy)
        if proxy_config:
            launch_kwargs["proxy"] = proxy_config
        browser = playwright.chromium.launch(**launch_kwargs)
        context = browser.new_context()

        self._local.playwright = playwright
        self._local.browser = browser
        self._local.context = context
        with self._instances_lock:
            self._instances.append((playwright, browser, context))
        return context

    def _reset_browser(self):
        """Tear down this thread's browser state so it can be re-created cleanly."""
        context = getattr(self._local, "context", None)
        browser = getattr(self._local, "browser", None)
        playwright = getattr(self._local, "playwright", None)
        try:
            if context is not None:
                context.close()
        except Exception:
            pass
        try:
            if browser is not None:
                browser.close()
        except Exception:
            pass
        try:
            if playwright is not None:
                playwright.stop()
        except Exception:
            pass
        self._local.context = None
        self._local.browser = None
        self._local.playwright = None

    def _browse_url(self, raw_url: str) -> str:
        url = self._normalize_url(raw_url)
        ok, reason = self._validate_url(url)
        if not ok:
            return f"[WebBrowseTool Error: {reason}]"

        try:
            context = self._ensure_browser()
            page = context.new_page()
            response = page.goto(
                url,
                wait_until=self.wait_until,
                timeout=self.timeout_ms,
            )

            # Give JS-rendered pages a chance to settle without hard-failing.
            if self.wait_until != "networkidle":
                try:
                    page.wait_for_load_state(
                        "networkidle", timeout=min(self.timeout_ms, 5000)
                    )
                except Exception:
                    pass

            status = response.status if response is not None else "unknown"
            final_url = page.url
            title = page.title()
            body_text = page.evaluate("() => document.body ? document.body.innerText : ''")
            body_text = re.sub(r"\s+", " ", (body_text or "")).strip()
            if len(body_text) > self.max_text_chars:
                body_text = body_text[: self.max_text_chars].rstrip() + " ...[truncated]"

            links = page.evaluate(
                """(maxLinks) => {
                    const out = [];
                    const seen = new Set();
                    const nodes = Array.from(document.querySelectorAll('a[href]'));
                    for (const a of nodes) {
                        const href = (a.href || '').trim();
                        const text = (a.innerText || a.textContent || '').trim();
                        if (!href || seen.has(href)) continue;
                        seen.add(href);
                        out.push({text, href});
                        if (out.length >= maxLinks) break;
                    }
                    return out;
                }""",
                self.max_links,
            )
            page.close()

            link_lines = []
            for idx, item in enumerate(links, start=1):
                text = (item.get("text") or "").strip() or "(no anchor text)"
                href = item.get("href") or ""
                link_lines.append(f"{idx}. {text}\n   {href}")
            link_block = "\n".join(link_lines) if link_lines else "No links found."

            return (
                f"URL: {final_url}\n"
                f"HTTP status: {status}\n"
                f"Title: {title}\n\n"
                f"Page text:\n{body_text}\n\n"
                f"Top links:\n{link_block}"
            )
        except Exception as e:
            # Reset so the next call gets a fresh browser process instead of
            # reusing a crashed/exited instance.
            self._reset_browser()
            return f"[WebBrowseTool Error: {e}]"

    def instruction_string(self) -> str:
        return (
            "You can browse a webpage with Chromium using <browse>https://example.com</browse> to read its full content. Always use full URLs.\n"
            "- CRITICAL: Do NOT browse a page blindly after every search. Read the search snippets first. Only call the <browse> tag when you genuinely need deep details, specific data, or full context that is missing from the search snippets.\n"
            "- If the search snippets already provide sufficient and reliable information to answer the question, skip browsing and proceed to the final answer.\n"
            "- You must call <browse> tags in separate turns before generating the final answer. Do not output the final answer in the same turn as a browse call."
        )

    def execute_action(self, action: str):
        parsed_url, parsed_action, is_valid = self._parse_action(action)
        if not is_valid:
            observation = ""
            valid = False
            has_error = True
        else:
            observation = self._browse_url(parsed_url)
            valid = True
            has_error = observation.startswith("[WebBrowseTool Error:")
        return valid, has_error, observation, parsed_action

    def close(self):
        # Tear down the current thread's instance, then any others created by
        # worker threads (best-effort; cross-thread close may be a no-op).
        self._reset_browser()
        with self._instances_lock:
            instances = list(self._instances)
            self._instances.clear()
        for playwright, browser, context in instances:
            for closer in (context, browser):
                try:
                    if closer is not None:
                        closer.close()
                except Exception:
                    pass
            try:
                if playwright is not None:
                    playwright.stop()
            except Exception:
                pass

    def __del__(self):
        self.close()
