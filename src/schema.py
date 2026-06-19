"""
Schema standard way applicable for welcoming, handshaking and handovering message within the system
"""
from __future__ import annotations

from enum import Enum
from typing import Optional, List, Literal, Any

from pydantic import BaseModel, Field


class ProgressAssessment(str, Enum):
    PROGRESSING = "progressing"
    STUCK = "stuck"
    DONE = "done"


class ToolName(str, Enum):
    WEB_SEARCH = "web_search"
    CODE_EXECUTION = "code_execution"
    CHECK_BUDGET = "check_budget"
    FINAL_ANSWER = "final_answer"


class Action(BaseModel):
    tool: ToolName
    input: str = Field(default="", description="Raw input passed to the tool, or the final answer text")


class AgentStep(BaseModel):
    """One parsed LLM turn: its reasoning + self-assessment + chosen action."""
    step_number: int
    thought: str
    progress_assessment: ProgressAssessment
    action: Action
    raw_text: str = Field(repr=False)


class ToolResult(BaseModel):
    success: bool
    output: str = ""
    error: Optional[str] = None
    duration_ms: int = 0


class Observation(BaseModel):
    step_number: int
    tool: ToolName
    tool_input: str
    result: ToolResult


class ReplanEvent(BaseModel):
    """Replan or re route the action plan"""
    step_number: int
    trigger: Literal["self_reported_stuck", "loop_guard"]
    previous_action: Action
    note: str


class LLMCallLog(BaseModel):
    step_number: int
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost: float




class BudgetStatus(BaseModel):
    calls_used: int
    calls_limit: int
    cost_used: float
    cost_limit: float

    @property
    def calls_remaining(self) -> int:
        return max(0, self.calls_limit - self.calls_used)

    @property
    def cost_remaining(self) -> float:
        return max(0.0, round(self.cost_limit - self.cost_used, 6))

    def render(self) -> str:
        return (
            f"{self.calls_remaining}/{self.calls_limit} LLM calls remaining; "
            f"${self.cost_remaining:.4f}/${self.cost_limit:.2f} budget remaining"
        )


class TaskResult(BaseModel):
    task: str
    status: Literal["completed", "budget_exceeded", "max_steps_reached", "error"]
    final_answer: Optional[str] = None
    steps: List[AgentStep] = Field(default_factory=list)
    observations: List[Observation] = Field(default_factory=list)
    replan_events: List[ReplanEvent] = Field(default_factory=list)
    llm_calls: List[LLMCallLog] = Field(default_factory=list)
    final_budget: BudgetStatus
    halt_reason: str = ""
