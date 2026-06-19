"""
Standalone sanity checks for the two non-negotiable safety mechanisms,
independent of the full agent loop:
  1. BudgetCalculator actually raises and stops at the exact limit (both
     call-count and cost dimensions, tested separately).
  2. CodeExecutionTool actually kills a runaway process at its timeout
     instead of hanging.

Run with: python -m tasks.test_safety_guards
"""
from __future__ import annotations

from src.budget import BudgetCalculator, BudgetExceededError
from src.tools import CodeExecutionTool


def test_call_count_cap():
    b = BudgetCalculator(max_calls=3, max_cost=10.0)
    for i in range(3):
        b.check_before_call()
        try:
            b.record_call(i + 1, "mock", "mock", 10, 10, 0.001)
        except BudgetExceededError:
            assert i == 2, f"Should only raise on the 3rd call, raised on call {i + 1}"
            print(f"PASS: call-count cap raised exactly on call {i + 1}/3")
            return
    raise AssertionError("Expected BudgetExceededError by the 3rd call, none raised.")


def test_cost_cap():
    b = BudgetCalculator(max_calls=100, max_cost=0.05)
    b.check_before_call()
    b.record_call(1, "mock", "mock", 100, 100, 0.04)
    assert b.cost_used == 0.04
    try:
        b.check_before_call()
        b.record_call(2, "mock", "mock", 100, 100, 0.03)
        raise AssertionError("Expected BudgetExceededError when cost crosses $0.05, none raised.")
    except BudgetExceededError as e:
        assert b.cost_used >= 0.05
        print(f"PASS: cost cap raised once cumulative cost hit ${b.cost_used:.4f} (limit ${b.max_cost})")


def test_check_before_call_blocks_when_already_exhausted():
    # record_call() itself already raises the instant a call crosses the cap
    # (tested above), so in normal operation check_before_call's own guard
    # never gets exercised by record_call. We still unit-test it directly,
    # since it's the first line of defense for any future caller (e.g. a
    # resumed/persisted run) that checks budget state without immediately
    # having just called record_call.
    b = BudgetCalculator(max_calls=2, max_cost=10.0)
    b.calls_used = 2  # simulate a budget that is already exhausted
    try:
        b.check_before_call()
        raise AssertionError("Expected check_before_call to raise once calls_used == max_calls.")
    except BudgetExceededError:
        print("PASS: check_before_call refuses a new call once the cap is already hit")


def test_code_execution_timeout_kills_process():
    tool = CodeExecutionTool(timeout=1)
    result = tool.run("import time; time.sleep(30)")
    assert result.success is False
    assert "timeout" in (result.error or "").lower()
    assert result.duration_ms < 2000, "Should be killed near the 1s timeout, not run for the full 30s"
    print(f"PASS: runaway code_execution killed after {result.duration_ms}ms (timeout=1s), error={result.error!r}")


def test_code_execution_no_bare_except_swallowing():
    tool = CodeExecutionTool(timeout=5)
    result = tool.run("this is not valid python ::::")
    assert result.success is False
    assert result.error  # a real, specific error message, not silently swallowed
    print(f"PASS: invalid code surfaces a real error instead of silent failure: {result.error[:80]!r}")


if __name__ == "__main__":
    test_call_count_cap()
    test_cost_cap()
    test_check_before_call_blocks_when_already_exhausted()
    test_code_execution_timeout_kills_process()
    test_code_execution_no_bare_except_swallowing()
    print("\nAll safety-guard sanity checks passed.")
