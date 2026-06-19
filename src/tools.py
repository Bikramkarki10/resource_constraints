"""
Tool implementations.

Exactly 3 tools as required:
  1. web_search       -- real web search (DuckDuckGo HTML endpoint, no API key needed)
  2. code_execution    -- sandboxed-ish subprocess execution of Python snippets
  3. check_budget       -- custom tool: lets the agent introspect its OWN remaining
                          budget mid-task. This is the "additional feature" choice
                          for a resource-constrained project: it gives the agent a
                          grounded, non-hallucinated way to decide "should I wrap up
                          now?" instead of guessing, and it's exercised directly in
                          Task 5 of the test suite.

Every tool method has an explicit timeout parameter and every except clause names
a specific exception and returns a structured failure -- no bare `except: pass`.
"""
from __future__ import annotations

import subprocess
import sys
import time
from typing import TYPE_CHECKING

import requests

from src.schema import ToolResult

if TYPE_CHECKING:
    from src.budget import BudgetCalculator

DEFAULT_WEB_TIMEOUT = 8
DEFAULT_CODE_TIMEOUT = 5


class WebSearchTool:
    name = "web_search"
    description = "Search the web for a query string. Returns short text snippets of top results."

    def __init__(self, timeout: int = DEFAULT_WEB_TIMEOUT):
        self.timeout = timeout

    def run(self, query: str) -> ToolResult:
        start = time.monotonic() 
        query = (query or "").strip()
        if not query:
            return ToolResult(success=False, error="Empty search query.",
                               duration_ms=int((time.monotonic() - start) * 1000))
        try:
            resp = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0 (research-agent/1.0)"},
                timeout=self.timeout,
            )
        except requests.Timeout:
            return ToolResult(success=False, error=f"web_search timed out after {self.timeout}s",
                               duration_ms=int((time.monotonic() - start) * 1000))
        except requests.RequestException as e:
            return ToolResult(success=False, error=f"web_search request failed: {e}",
                               duration_ms=int((time.monotonic() - start) * 1000))

        if resp.status_code != 200:
            return ToolResult(success=False, error=f"web_search returned HTTP {resp.status_code}",
                               duration_ms=int((time.monotonic() - start) * 1000))

        snippets = self._extract_snippets(resp.text, limit=5)
        duration = int((time.monotonic() - start) * 1000)
        if not snippets:
            return ToolResult(success=True, output="No results found.", duration_ms=duration)
        return ToolResult(success=True, output="\n".join(snippets), duration_ms=duration)

    @staticmethod
    def _extract_snippets(html: str, limit: int) -> list[str]:
        # Lightweight, dependency-free extraction: DuckDuckGo's HTML endpoint
        # wraps each result snippet in class="result__snippet". A full HTML
        # parser (bs4) would be more robust; this is intentionally minimal to
        # keep the tool dependency footprint small (see decisions.md).
        import re
        matches = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', html, re.DOTALL)
        cleaned = []
        for m in matches[:limit]:
            text = re.sub(r"<[^>]+>", "", m)
            text = text.replace("&amp;", "&").replace("&#x27;", "'").replace("&quot;", '"').strip()
            if text:
                cleaned.append(text)
        return cleaned


class CodeExecutionTool:
    name = "code_execution"
    description = "Execute a short Python snippet and return its stdout. Use print() to emit results."

    def __init__(self, timeout: int = DEFAULT_CODE_TIMEOUT):
        self.timeout = timeout

    def run(self, code: str) -> ToolResult:
        start = time.monotonic()
        code = code or ""
        if not code.strip():
            return ToolResult(success=False, error="Empty code snippet.",
                               duration_ms=int((time.monotonic() - start) * 1000))
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True, text=True, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(success=False, error=f"code_execution exceeded {self.timeout}s timeout and was killed.",
                               duration_ms=int((time.monotonic() - start) * 1000))
        except OSError as e:
            return ToolResult(success=False, error=f"code_execution failed to start subprocess: {e}",
                               duration_ms=int((time.monotonic() - start) * 1000))

        duration = int((time.monotonic() - start) * 1000)
        if proc.returncode != 0:
            return ToolResult(success=False, error=f"Exit code {proc.returncode}: {proc.stderr.strip()[:800]}",
                               duration_ms=duration)
        return ToolResult(success=True, output=proc.stdout.strip()[:2000], duration_ms=duration)


class BudgetStatusTool:
    name = "check_budget"
    description = "Check your own remaining LLM call budget and dollar budget before deciding whether to continue."

    def __init__(self, budget_enforcer: "BudgetCalculator", timeout: int = 1):
        self.budget_enforcer = budget_enforcer
        self.timeout = timeout  # no I/O happens here; kept for interface consistency

    def run(self, _input: str = "") -> ToolResult:
        start = time.monotonic()
        try:
            status = self.budget_enforcer.status()
        except (AttributeError, ValueError) as e:
            return ToolResult(success=False, error=f"check_budget failed: {e}",
                               duration_ms=int((time.monotonic() - start) * 1000))
        return ToolResult(success=True, output=status.render(),
                           duration_ms=int((time.monotonic() - start) * 1000))
