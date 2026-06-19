"""
Hard budget enforcement.

This is the single most important file in the project: every other component
is allowed to fail softly (a tool can time out, the LLM can return garbage),
but this module is never allowed to fail softly. It is the backstop that
guarantees the agent cannot run away on cost or call count, even if every
other safeguard (prompting, loop detection, reflection) fails.

Enforcement strategy:
1. `check_before_call()` is called BEFORE every LLM request. If the budget is
   already exhausted, it raises immediately and no further LLM call or tool
   execution happens. This is the "stop immediately" path for the common case.
2. `record_call()` is called AFTER an LLM response comes back, since real
   token/cost numbers are only known post-hoc. If that single call's cost
   pushes us over the limit, it raises immediately, BEFORE the agent loop is
   allowed to act on the response (i.e. the tool implied by that response is
   never executed). This closes the only gap where a single oversized call
   could blow through the cap.
There is no code path in the agent loop that catches BudgetExceededError and
continues; the only thing that can happen after it is raised is a graceful,
reported shutdown.
"""
from __future__ import annotations

from src.schema import BudgetStatus, LLMCallLog


class BudgetExceededError(Exception):
    """Raised the instant either hard limit is breached. Always fatal to the run."""

    def __init__(self, status: BudgetStatus, reason: str):
        self.status = status
        self.reason = reason
        super().__init__(reason)


class BudgetCalculator:
    def __init__(self, max_calls: int = 10, max_cost: float = 0.20):
        if max_calls <= 0 or max_cost <= 0:
            raise ValueError("Budget limits must be positive.")
        self.max_calls = max_calls
        self.max_cost = max_cost
        self.calls_used = 0
        self.cost_used = 0.0
        self.call_log: list[LLMCallLog] = []

    def status(self) -> BudgetStatus:
        return BudgetStatus(
            calls_used=self.calls_used,
            calls_limit=self.max_calls,
            cost_used=round(self.cost_used, 6),
            cost_limit=self.max_cost,
        )

    def check_before_call(self) -> None:
        if self.calls_used >= self.max_calls:
            raise BudgetExceededError(
                self.status(),
                f"Call budget exhausted before request: {self.calls_used}/{self.max_calls} calls used.",
            )
        if self.cost_used >= self.max_cost:
            raise BudgetExceededError(
                self.status(),
                f"Cost budget exhausted before request: ${self.cost_used:.4f}/${self.max_cost:.2f} used.",
            )

    def record_call(self, step_number: int, provider: str, model: str,
                     input_tokens: int, output_tokens: int, cost: float) -> None:
        self.calls_used += 1
        self.cost_used += cost
        self.call_log.append(LLMCallLog(
            step_number=step_number, provider=provider, model=model,
            input_tokens=input_tokens, output_tokens=output_tokens, cost=cost,
        ))
        if self.calls_used >= self.max_calls:
            raise BudgetExceededError(
                self.status(),
                f"Call budget hit immediately after call {self.calls_used}: "
                f"{self.calls_used}/{self.max_calls} calls used. Halting before any action is taken.",
            )
        if self.cost_used >= self.max_cost:
            raise BudgetExceededError(
                self.status(),
                f"Cost budget hit immediately after call {self.calls_used}: "
                f"${self.cost_used:.4f}/${self.max_cost:.2f} used. Halting before any action is taken.",
            )
