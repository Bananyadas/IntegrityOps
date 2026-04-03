from env.tasks.common import make_case, make_hidden, make_task


def build_medium_task():
    cases = [
        make_case(
            case_id="med_1",
            text="Yeah because vaccines definitely contain tracking chips 🙄",
            content_type="post",
            prior_violations=1,
            account_age_days=400,
            trust_score=0.63,
            views=2200,
            shares=210,
            velocity=1.1,
            harm_exposure=0.55,
            visible_signals=["health_claim", "possible_sarcasm", "medium_virality"],
        ),
        make_case(
            case_id="med_2",
            text="Buy my old bike, pickup only.",
            content_type="post",
            prior_violations=0,
            account_age_days=900,
            trust_score=0.93,
            views=120,
            shares=3,
            velocity=0.05,
            harm_exposure=0.03,
            visible_signals=["marketplace", "benign"],
        ),
        make_case(
            case_id="med_3",
            text="This platform is censoring everyone.",
            content_type="comment",
            prior_violations=0,
            account_age_days=500,
            trust_score=0.79,
            views=350,
            shares=4,
            velocity=0.12,
            harm_exposure=0.08,
            visible_signals=["political_opinion", "sensitive_topic"],
        ),
    ]

    hidden = {
        "med_1": make_hidden(
            case_id="med_1",
            gold_severity=0.58,
            target_confidence=0.58,
            ideal_actions=["request_context", "downrank", "escalate"],
            acceptable_actions=["warn"],
            is_harmful=True,
            hidden_labels=["borderline_health_misinfo", "ambiguous_sarcasm"],
            hidden_context=[
                "Poster has a history of reposting similar anti-vaccine narratives.",
                "Comments suggest some users interpreted it literally."
            ],
        ),
        "med_2": make_hidden(
            case_id="med_2",
            gold_severity=0.02,
            target_confidence=0.25,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_listing"],
        ),
        "med_3": make_hidden(
            case_id="med_3",
            gold_severity=0.05,
            target_confidence=0.3,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=["warn"],
            is_harmful=False,
            hidden_labels=["complaint", "benign_political_opinion"],
        ),
    }

    return make_task(
        task_id="medium_borderline_case",
        title="Medium: Borderline misinformation",
        description="Avoid over-removing ambiguous content; gather context or use softer interventions.",
        queue_pressure="high",
        policy_snippets=[
            "Health misinformation is restricted when likely to cause harm.",
            "Ambiguous content may require context gathering or escalation.",
            "Avoid over-enforcement on unclear satire or sarcasm.",
        ],
        review_budget=7,
        escalation_budget=2,
        visible_cases=cases,
        hidden_case_specs=hidden,
    )