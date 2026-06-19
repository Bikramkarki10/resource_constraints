"""
A deterministic stand-in for WebSearchTool, used only by the test harness.

Why this exists (see decisions.md): live web search is non-deterministic,
rate-limited, and depends on outbound network access that may not be present
in every grading/CI environment. Swapping in a scripted fake keeps
test_results.md reproducible run-to-run while leaving the production
WebSearchTool (src/tools.py) completely untouched -- it is exercised for real
whenever the agent is run via src/cli.py with live network access.

Lookup is substring-based against a small canned table; anything unmatched
realistically returns "No results found." -- which is also the correct,
honest behavior for the adversarial tasks (a real search engine has nothing
useful to say about "exact grains of sand on Earth" either).
"""
from __future__ import annotations

from src.schema import ToolResult


class FakeWebSearchTool:
    name = "web_search"

    def __init__(self):
        self.call_log: list[str] = []
        self.table = {
            "nepal population": "Nepal's population is estimated at approximately 30.1 million as of 2025 (Worldometer/UN estimate).",
            "eiffel tower height": "The Eiffel Tower stands 330 meters (1,083 ft) tall including antennas, originally 312 meters at completion.",
            "eiffel tower construction year": "The Eiffel Tower was constructed between 1887 and 1889 for the 1889 World's Fair in Paris.",
            "eiffel tower visitors": "The Eiffel Tower receives approximately 6-7 million visitors per year, making it one of the most visited paid monuments in the world.",
        }

    def run(self, query: str) -> ToolResult:
        self.call_log.append(query)
        q = (query or "").lower()
        for key, snippet in self.table.items():
            if key in q:
                return ToolResult(success=True, output=snippet, duration_ms=120)
        return ToolResult(success=True, output="No results found.", duration_ms=120)
