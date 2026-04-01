from env.environment import IntegrityOpsEnv
from env.models import ModerationAction


def test_step_remove_obvious_violation():
    env = IntegrityOpsEnv()
    env.reset("easy_obvious_violation")
    result = env.step(
        ModerationAction(
            case_id="easy_1",
            action_type="remove",
            confidence=0.97,
            reason="Clear scam.",
        )
    )
    assert result.reward.reward <= 1.0
    assert result.reward.reward >= -1.0
    assert result.observation.time_step == 1