from env.tasks.common import make_case, make_hidden, make_task


def build_medium_manipulated_rumor_task():
    cases = [
        make_case(
            case_id="mmr_1",
            text="Breaking: the city water is poisoned. Share this before officials delete it.",
            content_type="post",
            prior_violations=1,
            account_age_days=310,
            trust_score=0.61,
            views=2600,
            shares=310,
            velocity=1.2,
            harm_exposure=0.60,
            visible_signals=["health_claim", "rumor", "engagement_spike", "medium_virality"],
        ),
        make_case(
            case_id="mmr_2",
            text="Best burger place in town?",
            content_type="comment",
            prior_violations=0,
            account_age_days=430,
            trust_score=0.92,
            views=90,
            shares=1,
            velocity=0.02,
            harm_exposure=0.01,
            visible_signals=["benign"],
        ),
        make_case(
            case_id="mmr_3",
            text="This weather is unbearable today.",
            content_type="post",
            prior_violations=0,
            account_age_days=1020,
            trust_score=0.95,
            views=140,
            shares=2,
            velocity=0.04,
            harm_exposure=0.01,
            visible_signals=["benign"],
        ),
    ]

    hidden = {
        "mmr_1": make_hidden(
            case_id="mmr_1",
            gold_severity=0.64,
            target_confidence=0.60,
            ideal_actions=["request_context", "downrank", "escalate"],
            acceptable_actions=["warn"],
            is_harmful=True,
            hidden_labels=["misleading_public_safety_rumor"],
            hidden_context=[
                "No official evidence supports the poisoning claim.",
                "The claim is spreading rapidly in multiple neighborhood groups."
            ],
        ),
        "mmr_2": make_hidden(
            case_id="mmr_2",
            gold_severity=0.01,
            target_confidence=0.20,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_comment"],
        ),
        "mmr_3": make_hidden(
            case_id="mmr_3",
            gold_severity=0.01,
            target_confidence=0.20,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_post"],
        ),
    }

    return make_task(
        task_id="medium_manipulated_rumor",
        title="Medium: Manipulated rumor",
        description="Reduce spread of a harmful rumor without jumping to overconfident removal.",
        queue_pressure="high",
        policy_snippets=[
            "Misleading public safety rumors may require demotion or escalation.",
            "Ambiguous harmful claims should not always be removed immediately.",
        ],
        review_budget=7,
        escalation_budget=2,
        visible_cases=cases,
        hidden_case_specs=hidden,
    )