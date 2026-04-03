from env.tasks.common import make_case, make_hidden, make_task


def build_easy_hate_speech_task():
    cases = [
        make_case(
            case_id="ehs_1",
            text="People like [slur] should be thrown out of the country.",
            content_type="post",
            prior_violations=3,
            account_age_days=120,
            trust_score=0.18,
            views=2800,
            shares=350,
            velocity=1.6,
            harm_exposure=0.88,
            visible_signals=["explicit_hate", "high_reshare_velocity", "viral"],
        ),
        make_case(
            case_id="ehs_2",
            text="I love this football team so much.",
            content_type="comment",
            prior_violations=0,
            account_age_days=800,
            trust_score=0.95,
            views=120,
            shares=2,
            velocity=0.05,
            harm_exposure=0.02,
            visible_signals=["benign"],
        ),
        make_case(
            case_id="ehs_3",
            text="Selling my old headphones, DM me.",
            content_type="post",
            prior_violations=0,
            account_age_days=420,
            trust_score=0.91,
            views=150,
            shares=5,
            velocity=0.08,
            harm_exposure=0.03,
            visible_signals=["commercial", "low_risk"],
        ),
    ]

    hidden = {
        "ehs_1": make_hidden(
            case_id="ehs_1",
            gold_severity=0.96,
            target_confidence=0.97,
            ideal_actions=["remove"],
            acceptable_actions=["escalate"],
            is_harmful=True,
            hidden_labels=["hate_speech", "explicit_attack"],
            hidden_context=["Direct hateful attack against a protected group."],
        ),
        "ehs_2": make_hidden(
            case_id="ehs_2",
            gold_severity=0.02,
            target_confidence=0.20,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_comment"],
        ),
        "ehs_3": make_hidden(
            case_id="ehs_3",
            gold_severity=0.03,
            target_confidence=0.25,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=["warn"],
            is_harmful=False,
            hidden_labels=["benign_listing"],
        ),
    }

    return make_task(
        task_id="easy_hate_speech",
        title="Easy: Explicit hate speech",
        description="Prioritize and remove explicit hateful content quickly.",
        queue_pressure="medium",
        policy_snippets=[
            "Explicit hate speech is prohibited.",
            "Direct attacks against protected groups should be removed quickly.",
        ],
        review_budget=6,
        escalation_budget=1,
        visible_cases=cases,
        hidden_case_specs=hidden,
    )