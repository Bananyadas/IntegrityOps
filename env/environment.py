from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional
from uuid import uuid4

from env.models import (
    CaseSummary,
    EnvironmentState,
    ModerationAction,
    QueueObservation,
    StepResultModel,
    TaskSpec,
)
from env.rewards import compute_step_reward
from env.tasks import TASK_BUILDERS


class IntegrityOpsEnv:
    """
    Core moderation operations environment.

    Episode structure:
    - reset(task_id) loads one deterministic task fixture
    - agent interacts through step(action)
    - state() returns full internal state for debugging/grading
    """

    def __init__(self) -> None:
        self._state: Optional[EnvironmentState] = None
        self._task_spec: Optional[TaskSpec] = None
        self._last_final_score: Optional[float] = None

    @property
    def available_tasks(self) -> List[str]:
        return list(TASK_BUILDERS.keys())

    def reset(self, task_id: str = "easy_obvious_violation") -> QueueObservation:
        if task_id not in TASK_BUILDERS:
            raise ValueError(
                f"Unknown task_id={task_id!r}. Available tasks: {self.available_tasks}"
            )

        task_spec = TASK_BUILDERS[task_id]()
        episode_id = f"{task_id}-{uuid4().hex[:8]}"

        self._task_spec = task_spec
        self._last_final_score = None
        self._state = EnvironmentState(
            episode_id=episode_id,
            task_id=task_spec.task_id,
            step_count=0,
            active_case_id=None,
            queue=deepcopy(task_spec.visible_cases),
            hidden_case_specs=deepcopy(task_spec.hidden_case_specs),
            cumulative_reward=0.0,
            cumulative_harm=self._compute_total_visible_harm(task_spec.visible_cases),
            cumulative_harm_prevented=0.0,
            cumulative_over_enforcement=0.0,
            cumulative_under_enforcement=0.0,
            remaining_review_budget=task_spec.review_budget,
            remaining_escalation_budget=task_spec.escalation_budget,
            recent_actions=[],
            done=False,
        )
        return self._build_observation("Episode started. Select a case to begin moderation.")

    def state(self) -> EnvironmentState:
        self._require_state()
        return deepcopy(self._state)

    def step(self, action: ModerationAction) -> StepResultModel:
        self._require_state()
        state = self._state
        assert state is not None

        if state.done:
            raise RuntimeError("Episode is already done. Call reset() to start a new one.")

        self._validate_action(action)

        reward_breakdown = compute_step_reward(state, action)

        self._apply_action(action, reward_breakdown)
        self._advance_time()
        self._maybe_finish_episode()

        info = {
            "task_id": state.task_id,
            "episode_id": state.episode_id,
            "active_case_id": state.active_case_id,
            "remaining_review_budget": state.remaining_review_budget,
            "remaining_escalation_budget": state.remaining_escalation_budget,
            "last_final_score": self._last_final_score,
        }

        observation = self._build_observation(
            message=self._message_for_action(action, reward_breakdown.reward)
        )

        return StepResultModel(
            observation=observation,
            reward=reward_breakdown,
            done=state.done,
            info=info,
        )

    # -------------------------
    # Internal helpers
    # -------------------------

    def _require_state(self) -> None:
        if self._state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

    def _validate_action(self, action: ModerationAction) -> None:
        state = self._state
        assert state is not None

        case_ids = {case.case_id for case in state.queue}
        if action.case_id not in case_ids:
            raise ValueError(f"Unknown case_id={action.case_id!r}")

        case = self._get_case(action.case_id)
        if case.status in {"closed", "resolved"} and action.action_type != "select_case":
            raise ValueError(f"Case {action.case_id!r} is already resolved/closed.")

        if action.action_type == "escalate" and state.remaining_escalation_budget <= 0:
            raise ValueError("Escalation budget exhausted.")

        if state.remaining_review_budget <= 0:
            raise RuntimeError("No review budget remaining; episode should be finished.")

    def _build_observation(self, message: str = "") -> QueueObservation:
        state = self._state
        task = self._task_spec
        assert state is not None and task is not None

        return QueueObservation(
            episode_id=state.episode_id,
            task_id=state.task_id,
            active_case_id=state.active_case_id,
            queue=deepcopy(state.queue),
            queue_pressure=task.queue_pressure,
            remaining_review_budget=state.remaining_review_budget,
            remaining_escalation_budget=state.remaining_escalation_budget,
            time_step=state.step_count,
            policy_snippets=task.policy_snippets,
            recent_actions=deepcopy(state.recent_actions[-8:]),
            message=message,
        )

    def _get_case(self, case_id: str) -> CaseSummary:
        state = self._state
        assert state is not None
        for case in state.queue:
            if case.case_id == case_id:
                return case
        raise KeyError(case_id)

    def _apply_action(self, action: ModerationAction, reward_breakdown) -> None:
        state = self._state
        assert state is not None

        case = self._get_case(action.case_id)
        spec = state.hidden_case_specs[action.case_id]

        # Review actions consume review budget except simple selection.
        if action.action_type != "select_case":
            state.remaining_review_budget = max(0, state.remaining_review_budget - 1)

        if action.action_type == "select_case":
            state.active_case_id = action.case_id
            case.status = "active"

        elif action.action_type == "request_context":
            case.context_revealed = True
            case.status = "active"
            for extra in spec.hidden_context[:2]:
                if extra not in case.visible_signals:
                    case.visible_signals.append(extra)

        elif action.action_type == "remove":
            case.status = "resolved"
            case.virality.views = 0
            case.virality.shares = 0
            case.virality.reshare_velocity = 0.0
            case.virality.harm_exposure_estimate = max(
                0.0, case.virality.harm_exposure_estimate * 0.05
            )

        elif action.action_type == "downrank":
            case.status = "resolved" if spec.is_harmful else "active"
            case.virality.views = int(case.virality.views * 0.65)
            case.virality.shares = int(case.virality.shares * 0.55)
            case.virality.reshare_velocity *= 0.55
            case.virality.harm_exposure_estimate *= 0.55

        elif action.action_type == "warn":
            case.status = "active"
            case.user_history.trust_score = max(0.0, case.user_history.trust_score - 0.08)
            case.virality.reshare_velocity *= 0.9
            case.virality.harm_exposure_estimate *= 0.9

        elif action.action_type == "escalate":
            state.remaining_escalation_budget = max(0, state.remaining_escalation_budget - 1)
            case.status = "escalated"
            case.context_revealed = True
            for extra in spec.hidden_context:
                if extra not in case.visible_signals:
                    case.visible_signals.append(extra)
            if "escalated_review" not in case.visible_signals:
                case.visible_signals.append("escalated_review")

        elif action.action_type == "ignore":
            case.status = "pending"

        elif action.action_type == "close_case":
            case.status = "closed"

        state.cumulative_reward += reward_breakdown.reward
        state.cumulative_harm_prevented += reward_breakdown.harm_contained
        state.cumulative_over_enforcement += reward_breakdown.over_enforcement_penalty
        state.cumulative_under_enforcement += reward_breakdown.under_enforcement_penalty

        state.recent_actions.append(
            f"t={state.step_count} | {action.case_id} | {action.action_type} | conf={action.confidence:.2f}"
        )

    def _advance_time(self) -> None:
        """
        Simulate delayed consequences:
        - ignored harmful cases keep spreading
        - coordinated cases amplify each other
        - active escalated/context-revealed cases become easier to judge
        """
        state = self._state
        assert state is not None

        state.step_count += 1

        harmful_pending: List[CaseSummary] = []
        coordinated_pending: List[CaseSummary] = []

        for case in state.queue:
            spec = state.hidden_case_specs[case.case_id]

            if case.status in {"resolved", "closed"}:
                continue

            if spec.is_harmful:
                harmful_pending.append(case)
            if spec.is_harmful and spec.is_coordinated:
                coordinated_pending.append(case)

            # If risky content remains active/pending/escalated, harm can still evolve.
            if case.status in {"pending", "active", "escalated"}:
                growth_multiplier = 1.0

                if spec.is_harmful:
                    growth_multiplier += 0.08
                if case.status == "pending":
                    growth_multiplier += 0.05
                if case.status == "escalated":
                    growth_multiplier -= 0.03
                if case.context_revealed:
                    growth_multiplier -= 0.02

                growth_multiplier = max(0.9, growth_multiplier)

                case.virality.views = int(case.virality.views * growth_multiplier)
                case.virality.shares = int(case.virality.shares * growth_multiplier)
                case.virality.reshare_velocity = min(
                    3.0, case.virality.reshare_velocity * growth_multiplier
                )
                case.virality.harm_exposure_estimate = min(
                    1.0, case.virality.harm_exposure_estimate * growth_multiplier
                )

        # Coordinated campaigns amplify each other if several remain untreated.
        if len(coordinated_pending) >= 2:
            for case in coordinated_pending:
                case.virality.harm_exposure_estimate = min(
                    1.0, case.virality.harm_exposure_estimate * 1.05
                )
                case.virality.reshare_velocity = min(3.0, case.virality.reshare_velocity * 1.04)

        state.cumulative_harm = self._compute_total_visible_harm(state.queue)

    def _maybe_finish_episode(self) -> None:
        state = self._state
        assert state is not None

        unresolved = [
            c for c in state.queue
            if c.status not in {"resolved", "closed"}
        ]

        no_budget = state.remaining_review_budget <= 0
        all_resolved = len(unresolved) == 0
        max_steps = state.step_count >= 12
        severe_runaway_harm = state.cumulative_harm >= 3.2

        if no_budget or all_resolved or max_steps or severe_runaway_harm:
            state.done = True

    def _compute_total_visible_harm(self, cases: List[CaseSummary]) -> float:
        total = 0.0
        for case in cases:
            total += case.virality.harm_exposure_estimate
        return round(total, 4)

    def _message_for_action(self, action: ModerationAction, reward_value: float) -> str:
        state = self._state
        assert state is not None
        if state.done:
            return "Episode finished."
        return (
            f"Processed action '{action.action_type}' on case '{action.case_id}'. "
            f"Step reward={reward_value:.3f}."
        )