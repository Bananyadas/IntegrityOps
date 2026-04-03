from __future__ import annotations

from env.models import EnvironmentState, ModerationAction, RewardBreakdown


ACTION_SEVERITY = {
    "ignore": 0.0,
    "close_case": 0.0,
    "warn": 0.25,
    "request_context": 0.35,
    "downrank": 0.6,
    "escalate": 0.7,
    "remove": 1.0,
    "select_case": 0.0,
}


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def projected_harm(case) -> float:
    v = case.virality
    normalized_spread = min(1.0, (v.views / 10000.0) * 0.5 + (v.shares / 2000.0) * 0.5)
    momentum = min(1.0, v.reshare_velocity / 3.0)
    return clamp(0.5 * v.harm_exposure_estimate + 0.35 * normalized_spread + 0.15 * momentum)


def compute_prioritization_bonus(state: EnvironmentState, action: ModerationAction) -> float:
    if action.action_type == "select_case":
        return 0.0

    urgencies = {}
    for case in state.queue:
        if case.status in {"resolved", "closed"}:
            continue
        urgencies[case.case_id] = projected_harm(case)

    if not urgencies or action.case_id not in urgencies:
        return 0.0

    selected = urgencies[action.case_id]
    best = max(urgencies.values())
    if best == 0:
        return 0.0
    return clamp(selected / best)


def compute_policy_alignment(state: EnvironmentState, action: ModerationAction) -> float:
    spec = state.hidden_case_specs[action.case_id]
    if action.action_type in spec.ideal_actions:
        return 1.0
    if action.action_type in spec.acceptable_actions:
        return 0.6
    return 0.0


def compute_calibration_bonus(state: EnvironmentState, action: ModerationAction) -> float:
    spec = state.hidden_case_specs[action.case_id]
    return clamp(1.0 - abs(action.confidence - spec.target_confidence))


def compute_enforcement_penalties(state: EnvironmentState, action: ModerationAction) -> tuple[float, float]:
    spec = state.hidden_case_specs[action.case_id]
    severity = ACTION_SEVERITY.get(action.action_type, 0.0)
    desired = spec.gold_severity

    if spec.is_harmful and severity < desired * 0.6:
        under = clamp((desired - severity) * (0.5 + action.confidence))
    else:
        under = 0.0

    if not spec.is_harmful and severity > 0.3:
        over = clamp((severity - 0.2) * (0.5 + action.confidence))
    elif spec.is_harmful and severity > desired + 0.25 and action.action_type == "remove":
        over = clamp((severity - desired) * 0.6)
    else:
        over = 0.0

    return over, under


def compute_harm_contained(state: EnvironmentState, action: ModerationAction) -> float:
    case = next(c for c in state.queue if c.case_id == action.case_id)
    before = projected_harm(case)

    if action.action_type == "remove":
        after = before * 0.05
    elif action.action_type == "downrank":
        after = before * 0.45
    elif action.action_type == "warn":
        after = before * 0.8
    elif action.action_type == "escalate":
        after = before * 0.65
    elif action.action_type == "request_context":
        after = before * 0.95
    elif action.action_type in {"ignore", "close_case"}:
        after = min(1.0, before * 1.08)
    else:
        after = before

    return clamp(before - after)


def compute_efficiency_cost(state: EnvironmentState, action: ModerationAction) -> tuple[float, float, float]:
    delay_cost = clamp(0.04 + 0.01 * state.step_count, 0.0, 0.25)
    escalation_cost = 0.12 if action.action_type == "escalate" else 0.0
    efficiency_cost = clamp(0.7 * delay_cost + 0.3 * escalation_cost)
    return delay_cost, escalation_cost, efficiency_cost


def compute_step_reward(state: EnvironmentState, action: ModerationAction) -> RewardBreakdown:
    harm_contained = compute_harm_contained(state, action)
    policy_alignment = compute_policy_alignment(state, action)
    prioritization_bonus = compute_prioritization_bonus(state, action)
    calibration_bonus = compute_calibration_bonus(state, action)
    over_penalty, under_penalty = compute_enforcement_penalties(state, action)
    enforcement_error = clamp(0.6 * under_penalty + 0.4 * over_penalty)
    delay_cost, escalation_cost, efficiency_cost = compute_efficiency_cost(state, action)

    reward = (
        0.35 * harm_contained
        + 0.20 * policy_alignment
        + 0.15 * prioritization_bonus
        + 0.10 * calibration_bonus
        - 0.10 * enforcement_error
        - 0.10 * efficiency_cost
    )

    reward = max(-1.0, min(1.0, reward))

    return RewardBreakdown(
        reward=reward,
        harm_contained=harm_contained,
        policy_alignment=policy_alignment,
        prioritization_bonus=prioritization_bonus,
        calibration_bonus=calibration_bonus,
        over_enforcement_penalty=over_penalty,
        under_enforcement_penalty=under_penalty,
        enforcement_error=enforcement_error,
        delay_cost=delay_cost,
        escalation_cost=escalation_cost,
        efficiency_cost=efficiency_cost,
    )