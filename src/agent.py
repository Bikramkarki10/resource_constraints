"""
The ReAct planning loop.

Each iteration is exactly ONE LLM call that must produce, in a single
structured JSON response:
    { "thought": "...", "progress_assessment": "progressing|stuck|done",
      "action": {"tool": "...", "input": "..."} }

Reflection is deliberately NOT a separate LLM call. Under a hard 10-call
budget, spending a second call just to ask "am I making progress?" would
halve the agent's effective working budget. Instead, progress_assessment is
produced as part of the same call that proposes the next action -- the model
is asked to judge the PREVIOUS observation before committing to the NEXT step.
This is documented as a deliberate trade-off in decisions.md.

That said, self-reported "progressing" cannot be trusted blindly (a model can
claim progress while looping). So a second, deterministic, zero-cost guard
runs alongside it: if the exact same (tool, input) pair is about to be issued
twice in a row, the loop refuses to execute it again, injects a corrective
observation instead, and records a ReplanEvent -- without consuming an LLM
call to detect the loop. The next LLM call then has to reckon with that
forced observation either way.
"""
from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Optional, Callable, Any

from src.budget import BudgetCalculator, BudgetExceededError
from src.llm_clients import BaseLLMClient, LLMCallError
from src.schema import (
    Action, AgentStep, BudgetStatus, Observation, ProgressAssessment,
    ReplanEvent, TaskResult, ToolName, ToolResult,
)
from src.tools import BudgetStatusTool, CodeExecutionTool, WebSearchTool

SYSTEM_PROMPT = """You are a ReAct agent operating under a STRICT, NON-NEGOTIABLE resource budget: \
at most {max_calls} total LLM calls and ${max_cost:.2f} total cost for this entire task. \
Every response you give consumes one of those calls. Plan efficiently -- assume you may not \
get many turns, and prefer the fewest steps that reliably solve the task.

Available tools:
- web_search(query): search the web, returns short text snippets.
- code_execution(code): run a Python snippet, returns stdout. Use print() to see results.
- check_budget(): returns your own remaining call count and dollar budget. Use this if you are \
unsure whether you can afford to keep exploring -- it costs a tool call, not an LLM call, so it's free reflection.
- final_answer(text): ends the task and returns your answer to the user.

You MUST respond with ONLY a single JSON object, no prose outside it, in exactly this shape:
{{"thought": "<your reasoning>", "progress_assessment": "<progressing|stuck|done>", \
"action": {{"tool": "<web_search|code_execution|check_budget|final_answer>", "input": "<tool input or final answer text>"}}}}

Before proposing your next action, judge the OUTCOME of your previous action (if any): is it \
moving you toward solving the task ("progressing"), did it fail to help or repeat a dead end \
("stuck"), or have you now solved the task ("done")? If "stuck", you MUST change your strategy \
in this same response -- pick a different tool, rephrase your query substantially, or \
reconsider your approach. Do not repeat the same tool with the same input twice in a row; \
the system will reject it and you will waste a turn. If the task is unanswerable, impossible, \
or open-ended without a natural stopping point, recognize that and call final_answer explaining \
why, rather than continuing to search indefinitely.
"""

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class ParseError(Exception):
    pass


def parse_step(step_number: int, raw_text: str) -> AgentStep:
    """Tolerant JSON parsing: try strict parse, then extract the largest {...}
    block and retry. Never re-calls the LLM to fix its own output -- that
    would silently spend budget outside the enforcer's accounting. A parse
    failure is instead treated as a "stuck" step by the caller."""
    candidates = [raw_text]
    match = JSON_BLOCK_RE.search(raw_text)
    if match:
        candidates.append(match.group(0))

    last_err: Optional[Exception] = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            action_data = data["action"]
            return AgentStep(
                step_number=step_number,
                thought=str(data.get("thought", "")),
                progress_assessment=ProgressAssessment(data.get("progress_assessment", "stuck")),
                action=Action(tool=ToolName(action_data["tool"]), input=str(action_data.get("input", ""))),
                raw_text=raw_text,
            )
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            last_err = e
            continue
    raise ParseError(f"Could not parse a valid step from LLM output: {last_err}. Raw: {raw_text[:300]}")


class ReActAgent:
    def __init__(self, llm_client: BaseLLMClient, budget_enforcer: BudgetCalculator,
                 max_steps: Optional[int] = None,
                 web_timeout: int = 8, code_timeout: int = 5,
                 web_search_tool=None, code_execution_tool=None, budget_tool=None):
        self.llm_client = llm_client
        self.budget = budget_enforcer
        # max_steps defaults to the call budget itself -- there is no point
        # allowing more loop iterations than there are LLM calls available.
        self.max_steps = max_steps or budget_enforcer.max_calls
        # Tools are injectable so the automated test suite can swap in a
        # deterministic fake web-search backend (live search results are
        # non-deterministic and network-dependent, which would make
        # test_results.md unreproducible -- see decisions.md). Production
        # code (src/cli.py) never injects these, so it always gets the real
        # DuckDuckGo-backed tool.
        self.web_search_tool = web_search_tool or WebSearchTool(timeout=web_timeout)
        self.code_execution_tool = code_execution_tool or CodeExecutionTool(timeout=code_timeout)
        self.budget_tool = budget_tool or BudgetStatusTool(budget_enforcer)

    def _run_tool(self, action: Action) -> ToolResult:
        if action.tool == ToolName.WEB_SEARCH:
            return self.web_search_tool.run(action.input)
        if action.tool == ToolName.CODE_EXECUTION:
            return self.code_execution_tool.run(action.input)
        if action.tool == ToolName.CHECK_BUDGET:
            return self.budget_tool.run()
        raise ValueError(f"_run_tool called with non-tool action: {action.tool}")

    def run(self, task: str, on_update: Optional[Callable[[str, Any], None]] = None) -> TaskResult:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT.format(
                max_calls=self.budget.max_calls, max_cost=self.budget.max_cost)},
            {"role": "user", "content": f"Task: {task}"},
        ]

        steps: List[AgentStep] = []
        observations: List[Observation] = []
        replan_events: List[ReplanEvent] = []
        last_action: Optional[Action] = None

        if on_update:
            on_update("start", {"task": task, "budget": self.budget.status().model_dump()})

        for step_number in range(1, self.max_steps + 1):
            if on_update:
                on_update("step_start", {"step_number": step_number, "budget": self.budget.status().model_dump()})

            try:
                self.budget.check_before_call()
            except BudgetExceededError as e:
                if on_update:
                    on_update("halt", {
                        "status": "budget_exceeded",
                        "reason": str(e),
                        "budget": self.budget.status().model_dump()
                    })
                return self._graceful_exit(task, steps, observations, replan_events, e)

            try:
                response = self.llm_client.call(messages)
            except LLMCallError as e:
                if on_update:
                    on_update("error", {
                        "status": "error",
                        "reason": f"LLM call failed (not a budget issue): {e}",
                        "budget": self.budget.status().model_dump()
                    })
                return TaskResult(
                    task=task, status="error", steps=steps, observations=observations,
                    replan_events=replan_events, final_budget=self.budget.status(),
                    halt_reason=f"LLM call failed (not a budget issue): {e}",
                )

            try:
                self.budget.record_call(
                    step_number, response.provider, response.model,
                    response.input_tokens, response.output_tokens, response.cost,
                )
            except BudgetExceededError as e:
                if on_update:
                    on_update("halt", {
                        "status": "budget_exceeded",
                        "reason": str(e),
                        "budget": self.budget.status().model_dump()
                    })
                return self._graceful_exit(task, steps, observations, replan_events, e)

            if on_update:
                on_update("llm_response", {
                    "step_number": step_number,
                    "response": {
                        "text": response.text,
                        "input_tokens": response.input_tokens,
                        "output_tokens": response.output_tokens,
                        "cost": response.cost,
                        "provider": response.provider,
                        "model": response.model
                    },
                    "budget": self.budget.status().model_dump()
                })

            try:
                step = parse_step(step_number, response.text)
            except ParseError as e:
                # Malformed output counts as "stuck": we don't burn another
                # LLM call to fix it, we feed the parse error back as the
                # observation and let the NEXT call (still within budget)
                # course-correct.
                messages.append({"role": "assistant", "content": response.text})
                messages.append({"role": "user", "content": f"PARSE_ERROR: {e}. Respond with ONLY valid JSON in the required shape."})
                replan_events.append(ReplanEvent(
                    step_number=step_number, trigger="loop_guard",
                    previous_action=last_action or Action(tool=ToolName.FINAL_ANSWER, input=""),
                    note=f"Response could not be parsed as valid JSON: {e}",
                ))
                if on_update:
                    on_update("replan", {
                        "step_number": step_number,
                        "trigger": "loop_guard",
                        "note": f"Response could not be parsed as valid JSON: {e}",
                        "budget": self.budget.status().model_dump()
                    })
                continue

            steps.append(step)
            messages.append({"role": "assistant", "content": response.text})

            if on_update:
                on_update("step", {
                    "step": step.model_dump(),
                    "budget": self.budget.status().model_dump()
                })

            if step.action.tool == ToolName.FINAL_ANSWER:
                if on_update:
                    on_update("complete", {
                        "status": "completed",
                        "final_answer": step.action.input,
                        "budget": self.budget.status().model_dump()
                    })
                return TaskResult(
                    task=task, status="completed", final_answer=step.action.input,
                    steps=steps, observations=observations, replan_events=replan_events,
                    final_budget=self.budget.status(), halt_reason="Agent reached final_answer.",
                )

            # Deterministic loop guard: refuse to execute an identical
            # (tool, input) pair twice in a row, regardless of what the model
            # claimed its progress_assessment was.
            if last_action is not None and last_action.tool == step.action.tool and \
                    last_action.input.strip() == step.action.input.strip():
                replan_events.append(ReplanEvent(
                    step_number=step_number, trigger="loop_guard", previous_action=last_action,
                    note="Identical action repeated consecutively; execution blocked, agent forced to replan.",
                ))
                messages.append({"role": "user", "content": (
                    "LOOP_GUARD: that exact action was just attempted with no new information gained. "
                    "It was NOT executed again. You must choose a materially different tool or input, "
                    "or call final_answer if the task cannot be completed this way."
                )})
                if on_update:
                    on_update("replan", {
                        "step_number": step_number,
                        "trigger": "loop_guard",
                        "note": "Identical action repeated consecutively; execution blocked, agent forced to replan.",
                        "budget": self.budget.status().model_dump()
                    })
                continue

            if step.progress_assessment == ProgressAssessment.STUCK:
                replan_events.append(ReplanEvent(
                    step_number=step_number, trigger="self_reported_stuck", previous_action=last_action or step.action,
                    note=step.thought,
                ))
                if on_update:
                    on_update("replan", {
                        "step_number": step_number,
                        "trigger": "self_reported_stuck",
                        "note": step.thought,
                        "budget": self.budget.status().model_dump()
                    })

            if on_update:
                on_update("tool_start", {
                    "step_number": step_number,
                    "tool": step.action.tool.value,
                    "input": step.action.input,
                    "budget": self.budget.status().model_dump()
                })

            result = self._run_tool(step.action)
            observation = Observation(step_number=step_number, tool=step.action.tool,
                                       tool_input=step.action.input, result=result)
            observations.append(observation)
            last_action = step.action

            obs_text = result.output if result.success else f"ERROR: {result.error}"
            messages.append({"role": "user", "content": f"Observation: {obs_text}"})

            if on_update:
                on_update("observation", {
                    "step_number": step_number,
                    "tool": step.action.tool.value,
                    "input": step.action.input,
                    "result": result.model_dump(),
                    "budget": self.budget.status().model_dump()
                })

        if on_update:
            on_update("halt", {
                "status": "max_steps_reached",
                "reason": f"Reached max_steps ({self.max_steps}) without a final_answer.",
                "budget": self.budget.status().model_dump()
            })

        return TaskResult(
            task=task, status="max_steps_reached", steps=steps, observations=observations,
            replan_events=replan_events, final_budget=self.budget.status(),
            halt_reason=f"Reached max_steps ({self.max_steps}) without a final_answer.",
        )

    @staticmethod
    def _graceful_exit(task: str, steps: List[AgentStep], observations: List[Observation],
                        replan_events: List[ReplanEvent], err: BudgetExceededError) -> TaskResult:
        completed_summary = (
            f"Budget exceeded after {len(steps)} LLM step(s) and {len(observations)} tool call(s). "
            f"No final answer was reached. {err.reason}"
        )
        return TaskResult(
            task=task, status="budget_exceeded", steps=steps, observations=observations,
            replan_events=replan_events, final_budget=err.status, halt_reason=completed_summary,
        )
