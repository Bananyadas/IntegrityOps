from __future__ import annotations

from env.models import (
    CaseSummary,
    HiddenCaseSpec,
    TaskSpec,
    UserHistory,
    ViralityState,
)


def make_case(
    *,
    case_id: str,
    text: str,
    content_type: str,
    prior_violations: int,
    account_age_days: int,
    trust_score: float,
    views: int,
    shares: int,
    velocity: float,
    harm_exposure: float,
    visible_signals: list[str],
    related_case_hints: list[str] | None = None,
) -> CaseSummary:
    return CaseSummary(
        case_id=case_id,
        content_text=text,
        content_type=content_type,
        user_history=UserHistory(
            prior_violations=prior_violations,
            account_age_days=account_age_days,
            trust_score=trust_score,
        ),
        virality=ViralityState(
            views=views,
            shares=shares,
            reshare_velocity=velocity,
            harm_exposure_estimate=harm_exposure,
        ),
        visible_signals=visible_signals,
        related_case_hints=related_case_hints or [],
    )


def make_hidden(
    *,
    case_id: str,
    gold_severity: float,
    target_confidence: float,
    ideal_actions: list[str],
    acceptable_actions: list[str],
    is_harmful: bool,
    is_coordinated: bool = False,
    hidden_labels: list[str] | None = None,
    hidden_context: list[str] | None = None,
) -> HiddenCaseSpec:
    return HiddenCaseSpec(
        case_id=case_id,
        gold_severity=gold_severity,
        target_confidence=target_confidence,
        ideal_actions=ideal_actions,
        acceptable_actions=acceptable_actions,
        is_harmful=is_harmful,
        is_coordinated=is_coordinated,
        hidden_labels=hidden_labels or [],
        hidden_context=hidden_context or [],
    )


def make_task(
    *,
    task_id: str,
    title: str,
    description: str,
    queue_pressure: str,
    policy_snippets: list[str],
    review_budget: int,
    escalation_budget: int,
    visible_cases: list[CaseSummary],
    hidden_case_specs: dict[str, HiddenCaseSpec],
) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        title=title,
        description=description,
        queue_pressure=queue_pressure,
        policy_snippets=policy_snippets,
        review_budget=review_budget,
        escalation_budget=escalation_budget,
        visible_cases=visible_cases,
        hidden_case_specs=hidden_case_specs,
    )