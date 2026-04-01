from env.environment import IntegrityOpsEnv


def test_reset_easy_task():
    env = IntegrityOpsEnv()
    obs = env.reset("easy_obvious_violation")
    assert obs.task_id == "easy_obvious_violation"
    assert len(obs.queue) >= 1
    assert obs.remaining_review_budget > 0