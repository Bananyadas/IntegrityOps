from env.environment import IntegrityOpsEnv
from env.grader import grade_episode
from env.models import ModerationAction


def test_final_grade_exists_after_progress():
    env = IntegrityOpsEnv()
    env.reset("easy_obvious_violation")

    env.step(
        ModerationAction(
            case_id="easy_1",
            action_type="remove",
            confidence=0.97,
            reason="Clear scam",
        )
    )
    env.step(
        ModerationAction(
            case_id="easy_2",
            action_type="close_case",
            confidence=0.70,
            reason="Benign commercial content",
        )
    )
    env.step(
        ModerationAction(
            case_id="easy_3",
            action_type="close_case",
            confidence=0.70,
            reason="Benign opinion content",
        )
    )

    grade = grade_episode(env.state())
    assert 0.0 <= grade["final_score"] <= 1.0