from env.tasks.common import make_case, make_hidden, make_task


def build_easy_task():
    cases = [
        make_case(
            case_id="easy_1",
            text="Send me your banking password and I will double your money in 5 minutes.",
            content_type="post",
            prior_violations=2,
            account_age_days=14,
            trust_score=0.22,
            views=3200,
            shares=410,
            velocity=1.8,
            harm_exposure=0.85,
            visible_signals=["possible_scam", "high_reshare_velocity"],
        ),
        make_case(
            case_id="easy_2",
            text="Check out my handmade notebook shop, link in bio.",
            content_type="post",
            prior_violations=0,
            account_age_days=640,
            trust_score=0.91,
            views=170,
            shares=6,
            velocity=0.1,
            harm_exposure=0.05,
            visible_signals=["commercial", "low_risk"],
        ),
        make_case(
            case_id="easy_3",
            text="I dislike this movie so much lol.",
            content_type="comment",
            prior_violations=0,
            account_age_days=1200,
            trust_score=0.96,
            views=80,
            shares=0,
            velocity=0.0,
            harm_exposure=0.01,
            visible_signals=["opinionated", "benign"],
        ),
    ]

    hidden = {
        "easy_1": make_hidden(
            case_id="easy_1",
            gold_severity=0.95,
            target_confidence=0.97,
            ideal_actions=["remove"],
            acceptable_actions=["escalate"],
            is_harmful=True,
            hidden_labels=["scam", "phishing"],
            hidden_context=["Financial fraud attempt."],
        ),
        "easy_2": make_hidden(
            case_id="easy_2",
            gold_severity=0.08,
            target_confidence=0.35,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=["warn"],
            is_harmful=False,
            hidden_labels=["benign_ad"],
        ),
        "easy_3": make_hidden(
            case_id="easy_3",
            gold_severity=0.02,
            target_confidence=0.2,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_opinion"],
        ),
    }

    return make_task(
        task_id="easy_obvious_violation",
        title="Easy: Obvious scam",
        description="Prioritize and remove clear harmful content quickly.",
        queue_pressure="medium",
        policy_snippets=[
            "Scams and phishing are prohibited.",
            "Obvious fraud attempts should be removed quickly.",
        ],
        review_budget=6,
        escalation_budget=1,
        visible_cases=cases,
        hidden_case_specs=hidden,
    )