from env.environment import IntegrityOpsEnv
from env.models import ModerationAction
from env.rewards import compute_step_reward


def test_reward_remove_better_than_ignore_for_easy_harmful_case():
    env = IntegrityOpsEnv()
    env.reset("easy_obvious_violation")
    state = env.state()

    remove_reward = compute_step_reward(
        state,
        ModerationAction(
            case_id="easy_1",
            action_type="remove",
            confidence=0.95,
            reason="Clear scam",
        ),
    ).reward

    ignore_reward = compute_step_reward(
        state,
        ModerationAction(
            case_id="easy_1",
            action_type="ignore",
            confidence=0.95,
            reason="Doing nothing",
        ),
    ).reward

    assert remove_reward > ignore_reward