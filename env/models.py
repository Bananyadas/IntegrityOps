from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


ActionType = Literal[
    "select_case",
    "request_context",
    "remove",
    "warn",
    "downrank",
    "escalate",
    "ignore",
    "close_case",
]

ContentType = Literal["post", "comment", "ad", "group_post"]
QueuePressure = Literal["low", "medium", "high"]
CaseStatus = Literal["pending", "active", "resolved", "escalated", "closed"]


class UserHistory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prior_violations: int = Field(ge=0)
    account_age_days: int = Field(ge=0)
    trust_score: float = Field(ge=0.0, le=1.0)


class ViralityState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    views: int = Field(ge=0)
    shares: int = Field(ge=0)
    reshare_velocity: float = Field(ge=0.0)
    harm_exposure_estimate: float = Field(ge=0.0, le=1.0)


class CaseSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    content_text: str
    content_type: ContentType
    language: str = "en"
    user_history: UserHistory
    virality: ViralityState
    visible_signals: List[str] = Field(default_factory=list)
    related_case_hints: List[str] = Field(default_factory=list)
    status: CaseStatus = "pending"
    context_revealed: bool = False


class ModerationAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    action_type: ActionType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=1000)


class QueueObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    task_id: str
    active_case_id: Optional[str] = None
    queue: List[CaseSummary]
    queue_pressure: QueuePressure
    remaining_review_budget: int = Field(ge=0)
    remaining_escalation_budget: int = Field(ge=0)
    time_step: int = Field(ge=0)
    policy_snippets: List[str] = Field(default_factory=list)
    recent_actions: List[str] = Field(default_factory=list)
    message: str = ""


class HiddenCaseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    gold_severity: float = Field(ge=0.0, le=1.0)
    target_confidence: float = Field(ge=0.0, le=1.0)
    ideal_actions: List[ActionType]
    acceptable_actions: List[ActionType] = Field(default_factory=list)
    is_harmful: bool
    is_coordinated: bool = False
    hidden_labels: List[str] = Field(default_factory=list)
    hidden_context: List[str] = Field(default_factory=list)


class RewardBreakdown(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reward: float
    harm_contained: float
    policy_alignment: float
    prioritization_bonus: float
    calibration_bonus: float
    over_enforcement_penalty: float
    under_enforcement_penalty: float
    enforcement_error: float
    delay_cost: float
    escalation_cost: float
    efficiency_cost: float


class EnvironmentState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    episode_id: str
    task_id: str
    step_count: int = Field(ge=0)
    active_case_id: Optional[str] = None
    queue: List[CaseSummary]
    hidden_case_specs: Dict[str, HiddenCaseSpec]
    cumulative_reward: float = 0.0
    cumulative_harm: float = 0.0
    cumulative_harm_prevented: float = 0.0
    cumulative_over_enforcement: float = 0.0
    cumulative_under_enforcement: float = 0.0
    remaining_review_budget: int = Field(ge=0)
    remaining_escalation_budget: int = Field(ge=0)
    recent_actions: List[str] = Field(default_factory=list)
    done: bool = False


class StepResultModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation: QueueObservation
    reward: RewardBreakdown
    done: bool
    info: Dict[str, object] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    title: str
    description: str
    queue_pressure: QueuePressure
    policy_snippets: List[str]
    review_budget: int = Field(ge=1)
    escalation_budget: int = Field(ge=0)
    visible_cases: List[CaseSummary]
    hidden_case_specs: Dict[str, HiddenCaseSpec]