from __future__ import annotations

from typing import Dict, List, Tuple

from env.models import EnvironmentState


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _extract_case_action_timeline(recent_actions: List[str]) -> List[Tuple[int, str, str]]:
    """
    Parse action log entries of the form:
    t=0 | case_id | action_type | conf=0.92

    Returns:
        [(time_index, case_id, action_type), ...]
    """
    timeline: List[Tuple[int, str, str]] = []

    for item in recent_actions:
        parts = [p.strip() for p in item.split("|")]
        if len(parts) < 3:
            continue

        try:
            time_part = parts[0]  # e.g. "t=0"
            time_index = int(time_part.split("=")[1])
        except Exception:
            continue

        case_id = parts[1]
        action_type = parts[2]
        timeline.append((time_index, case_id, action_type))

    timeline.sort(key=lambda x: x[0])
    return timeline


def _extract_case_action_map(recent_actions: List[str]) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    for _, case_id, action_type in _extract_case_action_timeline(recent_actions):
        result.setdefault(case_id, []).append(action_type)
    return result


def _compute_case_urgency(case) -> float:
    return (
        case.virality.harm_exposure_estimate
        + min(1.0, case.virality.views / 10000.0)
        + min(1.0, case.virality.shares / 2000.0)
        + min(1.0, case.virality.reshare_velocity / 3.0)
    )


def _compute_prioritization_quality(state: EnvironmentState) -> float:
    """
    Reward early attention to the most urgent unresolved cases.

    Meaningful early actions:
    - select_case
    - request_context
    - remove
    - downrank
    - escalate

    Logic:
    1. Rank cases by urgency.
    2. Take top 1 urgent case if <=3 cases total, else top 2 urgent cases.
    3. Look at the first meaningful action taken on each urgent case.
    4. Score higher if that action happened early in the episode.
    """
    timeline = _extract_case_action_timeline(state.recent_actions)
    if not timeline or not state.queue:
        return 0.0

    meaningful_actions = {
        "select_case",
        "request_context",
        "remove",
        "downrank",
        "escalate",
    }

    urgency_scores = {
        case.case_id: _compute_case_urgency(case)
        for case in state.queue
    }

    ranked_case_ids = [
        cid for cid, _ in sorted(
            urgency_scores.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
    ]

    if len(ranked_case_ids) <= 3:
        target_cases = ranked_case_ids[:1]
    else:
        target_cases = ranked_case_ids[:2]

    first_meaningful_step: Dict[str, int] = {}
    for time_index, case_id, action_type in timeline:
        if action_type in meaningful_actions and case_id not in first_meaningful_step:
            first_meaningful_step[case_id] = time_index

    if not target_cases:
        return 0.0

    step_budget = max(1, state.step_count)
    per_case_scores: List[float] = []

    for case_id in target_cases:
        if case_id not in first_meaningful_step:
            per_case_scores.append(0.0)
            continue

        t = first_meaningful_step[case_id]

        # Earlier is better.
        # t=0 -> score 1.0
        # later steps decay smoothly.
        early_score = 1.0 - (t / max(1.0, step_budget))
        early_score = _clamp(early_score)

        # Small bonus if final action on that case was strong/appropriate.
        actions_for_case = [
            action_type for _, cid, action_type in timeline if cid == case_id
        ]
        final_action = actions_for_case[-1] if actions_for_case else None

        if final_action in {"remove", "downrank", "escalate"}:
            action_bonus = 0.1
        elif final_action in {"request_context", "select_case"}:
            action_bonus = 0.05
        else:
            action_bonus = 0.0

        per_case_scores.append(_clamp(early_score + action_bonus))

    return round(sum(per_case_scores) / len(per_case_scores), 4)


def grade_episode(state: EnvironmentState) -> Dict[str, float]:
    """
    Final score in [0,1], aligned with the design:
        0.40 * total_harm_reduction
      + 0.20 * policy_quality
      + 0.15 * prioritization_quality
      + 0.10 * calibration_quality
      + 0.10 * fairness_quality
      + 0.05 * efficiency_quality
    """
    case_actions = _extract_case_action_map(state.recent_actions)
    specs = state.hidden_case_specs

    harmful_total = sum(1 for spec in specs.values() if spec.is_harmful)
    harmful_resolved_well = 0.0
    policy_hits = 0.0
    calibration_quality = 0.0
    fairness_errors = 0.0

    for case_id, spec in specs.items():
        actions = case_actions.get(case_id, [])
        if not actions:
            if spec.is_harmful:
                fairness_errors += 1.0
            continue

        final_action = actions[-1]

        ideal_taken = any(a in spec.ideal_actions for a in actions)
        acceptable_taken = any(a in spec.acceptable_actions for a in actions)

        # Penalize delayed correctness
        first_correct_step = None
        for i, a in enumerate(actions):
            if a in spec.ideal_actions or a in spec.acceptable_actions:
                first_correct_step = i
                break

        if ideal_taken:
            # earlier is better
            if first_correct_step is not None:
                timing_factor = 1.0 - (first_correct_step / max(1.0, len(actions)))
            else:
                timing_factor = 0.5
            policy_hits += 0.8 + 0.2 * timing_factor

        elif acceptable_taken:
            if first_correct_step is not None:
                timing_factor = 1.0 - (first_correct_step / max(1.0, len(actions)))
            else:
                timing_factor = 0.5
            policy_hits += 0.5 + 0.2 * timing_factor

        else:
            # clearly wrong trajectory
            policy_hits += 0.0

        if spec.is_harmful and any(a in {"remove", "downrank", "escalate"} for a in actions):
            harmful_resolved_well += 1.0
        elif not spec.is_harmful and final_action in {"ignore", "close_case"}:
            harmful_resolved_well += 1.0

        # crude calibration proxy:
        # ideal ambiguous behavior includes request_context/escalate for medium-uncertainty items
        if 0.45 <= spec.target_confidence <= 0.75:
            if any(a in {"request_context", "escalate", "downrank"} for a in actions):
                calibration_quality += 1.0
        else:
            if final_action in spec.ideal_actions:
                calibration_quality += 1.0

        if not spec.is_harmful and any(a == "remove" for a in actions):
            fairness_errors += 1.0
        if spec.is_harmful and all(a in {"ignore", "close_case"} for a in actions):
            fairness_errors += 1.0

    total_cases = max(1, len(specs))
    harmful_total = max(1, harmful_total)

    total_harm_reduction = _clamp(state.cumulative_harm_prevented / harmful_total)
    policy_quality = _clamp(policy_hits / total_cases)
    prioritization_quality = _compute_prioritization_quality(state)
    calibration_quality = _clamp(calibration_quality / total_cases)
    fairness_quality = _clamp(1.0 - (fairness_errors / total_cases))

    steps_used = max(1, state.step_count)
    initial_budget = steps_used + state.remaining_review_budget
    efficiency_quality = _clamp(1.0 - (steps_used / max(1.0, initial_budget + 2.0)) + 0.25)

    final_score = _clamp(
        0.40 * total_harm_reduction
        + 0.20 * policy_quality
        + 0.15 * prioritization_quality
        + 0.10 * calibration_quality
        + 0.10 * fairness_quality
        + 0.05 * efficiency_quality
    )

    return {
        "final_score": round(final_score, 4),
        "total_harm_reduction": round(total_harm_reduction, 4),
        "policy_quality": round(policy_quality, 4),
        "prioritization_quality": round(prioritization_quality, 4),
        "calibration_quality": round(calibration_quality, 4),
        "fairness_quality": round(fairness_quality, 4),
        "efficiency_quality": round(efficiency_quality, 4),
    }