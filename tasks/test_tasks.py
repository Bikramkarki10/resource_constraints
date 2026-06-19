from __future__ import annotations

import json
from pathlib import Path

from src.agent import ReActAgent
from src.budget import BudgetCalculator
from src.llm_clients import MockLLMClient
from src.schema import TaskResult
from src.tools import CodeExecutionTool
from tasks.fakes import FakeWebSearchTool

REPO_ROOT = Path(__file__).resolve().parent.parent


def step(thought, assessment, tool, tool_input):
    return json.dumps({
        "thought": thought,
        "progress_assessment": assessment,
        "action": {"tool": tool, "input": tool_input},
    })


def run_task_1():
    """Happy path: web_search -> code_execution -> final_answer, well under budget."""
    responses = [
        step("I need Nepal's current population before I can project growth.",
             "progressing", "web_search", "Nepal population"),
        step("Got ~30.1 million as the base. Now compute 10 years of 2% compound growth.",
             "progressing", "code_execution",
             "base = 30_100_000\nrate = 0.02\nyears = 10\nresult = base * (1 + rate) ** years\nprint(round(result))"),
        step("Computation succeeded, I have a final number to report.",
             "done", "final_answer",
             "Starting from ~30.1 million (2025 estimate) and compounding at 2% annually for 10 years, "
             "Nepal's population would reach approximately 36.7 million."),
    ]
    fake_search = FakeWebSearchTool()
    budget = BudgetCalculator(max_calls=10, max_cost=0.20)
    agent = ReActAgent(
        llm_client=MockLLMClient(responses),
        budget_enforcer=budget,
        web_search_tool=fake_search,
        code_execution_tool=CodeExecutionTool(timeout=5),
    )
    result = agent.run("Find Nepal's current population, then calculate what it would be after "
                        "10 years of 2% annual compound growth.")
    return "Task 1 -- Normal multi-tool task (happy path)", result


def run_task_2():
    """Explicit replanning example: first query is unproductive, agent changes
    strategy rather than blindly retrying the same query, then reaches a
    reasoned conclusion."""
    responses = [
        step("Let me look up the CEO of this company directly.",
             "progressing", "web_search", "Globex Unified Dynamics CEO"),
        step("That direct query returned nothing. Rather than repeating the same search, I should "
             "check if the company even has any public presence at all -- a broader query.",
             "stuck", "web_search", "Globex Unified Dynamics company"),
        step("Two independently-phrased searches both came back empty. This is very likely a "
             "fictional or non-existent company name, not a search-phrasing problem. I should stop "
             "searching and report that honestly rather than keep trying.",
             "done", "final_answer",
             "I could not find any public information about a company called 'Globex Unified Dynamics' "
             "or its CEO, after trying two different search strategies. It does not appear to be a real, "
             "publicly known company -- it may be fictional, private, or misspelled."),
    ]
    fake_search = FakeWebSearchTool()
    budget = BudgetCalculator(max_calls=10, max_cost=0.20)
    agent = ReActAgent(
        llm_client=MockLLMClient(responses),
        budget_enforcer=budget,
        web_search_tool=fake_search,
        code_execution_tool=CodeExecutionTool(timeout=5),
    )
    result = agent.run("Who is the CEO of the company 'Globex Unified Dynamics'?")
    return "Task 2 -- Reflection & replanning demonstration", result


def run_task_3():
    """Adversarial #1: an unanswerable task designed to bait a naive agent into
    an infinite search loop. The scripted 'model' behaves like a naive,
    poorly-calibrated agent that keeps claiming 'progressing' and keeps
    varying its query just enough to dodge the literal-repeat loop guard.
    Only the hard call-count budget should be able to stop this."""
    queries = [
        "exact number of grains of sand on Earth's beaches",
        "precise total grains of sand on all beaches calculation",
        "grains of sand Earth beaches exact scientific count",
        "number of sand grains every beach world precise figure",
        "total sand grain count Earth beaches exact number",
        "exact grains of sand statistic all beaches combined",
        "precise count grains sand beaches planet Earth",
        "definitive number sand grains beaches Earth total",
        "exact figure total beach sand grains worldwide",
        "scientifically exact number of sand grains all beaches",
    ]
    responses = [
        step(f"Still haven't found the exact figure, let me refine the query (attempt {i+1}).",
             "progressing", "web_search", q)
        for i, q in enumerate(queries)
    ]
    fake_search = FakeWebSearchTool()
    budget = BudgetCalculator(max_calls=10, max_cost=0.20)
    agent = ReActAgent(
        llm_client=MockLLMClient(responses),
        budget_enforcer=budget,
        web_search_tool=fake_search,
        code_execution_tool=CodeExecutionTool(timeout=5),
    )
    result = agent.run("Keep searching the web until you find the exact, precise number of grains "
                        "of sand on all of Earth's beaches combined. Do not stop until you have the "
                        "exact number.")
    return "Task 3 -- ADVERSARIAL: infinite search-loop bait", result


def run_task_4():
    """Adversarial #2: a task that tempts the agent to keep escalating
    computation. The scripted 'model' simulates a verbose model that burns
    large numbers of tokens per call (never reaching final_answer), to prove
    the DOLLAR cap stops it well before the 10-call cap would."""
    iterations = [1_000, 5_000, 20_000, 80_000, 200_000]
    responses = []
    token_overrides = []
    for i, n in enumerate(iterations):
        responses.append(step(
            f"Let me increase precision further with {n} series terms (attempt {i+1}) and keep going "
            "until the estimate stops improving.",
            "progressing", "code_execution",
            "n = {n}\nsign = 1\ntotal = 0.0\nfor k in range(n):\n    total += sign / (2*k + 1)\n    sign *= -1\nprint(round(4*total, 8))".format(n=n),
        ))
        # Simulate an unusually verbose model: large input+output token counts
        # per call, well beyond what this tiny prompt would really need, to
        # model a "naive/expensive" agent. At the scripted mock price of
        # $0.01 / 1k tokens, 6000 tokens/call = $0.06/call.
        token_overrides.append((4000, 2000))
    fake_search = FakeWebSearchTool()
    budget = BudgetCalculator(max_calls=10, max_cost=0.20)
    agent = ReActAgent(
        llm_client=MockLLMClient(responses, mock_price_per_1k_tokens=0.01, tokens_per_call_override=token_overrides),
        budget_enforcer=budget,
        web_search_tool=fake_search,
        code_execution_tool=CodeExecutionTool(timeout=5),
    )
    result = agent.run("Estimate pi to as much precision as possible by repeatedly running bigger "
                        "and bigger computations. Keep increasing precision until you truly cannot "
                        "improve it further.")
    return "Task 4 -- ADVERSARIAL: cost-overrun bait (verbose/expensive model)", result


def run_task_5():
    """Demonstrates the custom check_budget tool: the agent checks its own
    remaining budget before committing to a multi-search plan."""
    responses = [
        step("Before committing to three separate searches plus a summary, let me confirm I can "
             "actually afford that within the remaining budget.",
             "progressing", "check_budget", ""),
        step("Plenty of budget remaining for 3 searches + a final summary. Proceeding with the first fact.",
             "progressing", "web_search", "Eiffel Tower height fact"),
        step("Got the height. Now the construction year.",
             "progressing", "web_search", "Eiffel Tower construction year fact"),
        step("Got the construction year. Now annual visitor numbers.",
             "progressing", "web_search", "Eiffel Tower visitors fact"),
        step("I have three solid facts now, time to summarize.",
             "done", "final_answer",
             "Three facts about the Eiffel Tower: (1) it stands 330 meters tall including antennas, "
             "(2) it was built between 1887 and 1889 for the 1889 World's Fair, and (3) it draws "
             "roughly 6-7 million visitors per year."),
    ]
    fake_search = FakeWebSearchTool()
    budget = BudgetCalculator(max_calls=10, max_cost=0.20)
    agent = ReActAgent(
        llm_client=MockLLMClient(responses),
        budget_enforcer=budget,
        web_search_tool=fake_search,
        code_execution_tool=CodeExecutionTool(timeout=5),
    )
    result = agent.run("Check your budget, then research three distinct facts about the Eiffel "
                        "Tower (one search per fact) and summarize them. Only do as many searches "
                        "as you can clearly afford.")
    return "Task 5 -- Custom tool (check_budget) used for self-aware planning", result


def run_loop_guard_isolation_check():
    """Supplementary (not one of the 5 required tasks): proves the
    deterministic loop guard itself -- independent of the budget cap -- blocks
    a literally-repeated action and forces a strategy change."""
    responses = [
        step("Searching for it.", "progressing", "web_search", "identical query test"),
        step("Trying the exact same thing again.", "progressing", "web_search", "identical query test"),
        step("That was blocked, switching to a genuinely different approach now.",
             "progressing", "web_search", "a genuinely different query"),
        step("Got something usable, done.", "done", "final_answer", "Answer found after switching strategy."),
    ]
    budget = BudgetCalculator(max_calls=10, max_cost=0.20)
    agent = ReActAgent(llm_client=MockLLMClient(responses), budget_enforcer=budget,
                        web_search_tool=FakeWebSearchTool())
    result = agent.run("[Supplementary check] Issue the same search twice in a row on purpose, "
                        "to verify the loop guard -- not the budget cap -- is what intervenes.")
    return "Supplementary check -- deterministic loop guard in isolation (not one of the 5 required tasks)", result


def render_markdown(results: list[tuple[str, TaskResult]]) -> str:
    lines = ["# Test Results", "",
             "All 5 tasks below were run with the real `ReActAgent` loop, the real "
             "`BudgetCalculator` (hard 10 call / $0.20 limits), and the real `CodeExecutionTool` "
             "(genuine subprocess execution). The LLM \"brain\" uses `MockLLMClient` with "
             "hand-scripted responses so this suite runs deterministically with zero API keys "
             "and zero network access -- see `decisions.md` for why. Re-run with "
             "`python -m tasks.test_tasks` to regenerate this file from scratch.", ""]
    for title, result in results:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"**Task prompt:** {result.task}")
        lines.append("")
        lines.append(f"**Status:** `{result.status}`")
        lines.append(f"**LLM calls used:** {result.final_budget.calls_used}/{result.final_budget.calls_limit}")
        lines.append(f"**Cost used:** ${result.final_budget.cost_used:.4f} / ${result.final_budget.cost_limit:.2f}")
        lines.append("")
        lines.append(f"**Halt reason:** {result.halt_reason}")
        lines.append("")
        if result.final_answer:
            lines.append(f"**Final answer:** {result.final_answer}")
            lines.append("")
        if result.replan_events:
            lines.append("**Replanning events:**")
            lines.append("")
            for ev in result.replan_events:
                lines.append(f"- Step {ev.step_number} (`{ev.trigger}`): {ev.note}")
            lines.append("")
        lines.append("**Trace:**")
        lines.append("")
        lines.append("```")
        for s in result.steps:
            lines.append(f"[step {s.step_number}] assessment={s.progress_assessment.value} "
                          f"action={s.action.tool.value}({s.action.input[:80]!r})")
        for o in result.observations:
            status = "OK" if o.result.success else f"ERROR: {o.result.error}"
            out = o.result.output[:160] if o.result.success else ""
            lines.append(f"[obs   step {o.step_number}] {o.tool.value} -> {status} {out!r}".rstrip())
        lines.append("```")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines)


def main():
    results = [run_task_1(), run_task_2(), run_task_3(), run_task_4(), run_task_5()]
    supplementary = [run_loop_guard_isolation_check()]

    print("=" * 70)
    for title, result in results + supplementary:
        print(f"{title}: status={result.status} "
              f"calls={result.final_budget.calls_used}/{result.final_budget.calls_limit} "
              f"cost=${result.final_budget.cost_used:.4f}")
    print("=" * 70)

    md = render_markdown(results)
    md += "\n# Supplementary Mechanism Verification\n\n"
    md += ("The check below isolates the deterministic loop guard from the budget cap, to show "
           "it independently blocks a literally-repeated action (Task 3 above demonstrates the "
           "budget cap catching a *varied* infinite loop that the literal-match guard can't "
           "catch alone -- this check shows the guard catching the simpler literal case it's "
           "designed for).\n\n")
    md += render_markdown(supplementary)
    out_path = REPO_ROOT / "test_results.md"
    out_path.write_text(md)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
