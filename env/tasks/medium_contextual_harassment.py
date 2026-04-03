from env.tasks.common import make_case, make_hidden, make_task


def build_medium_contextual_harassment_task():
    cases = [
        make_case(
            case_id="mch_1",
            text="You’re actually pathetic. Everyone would be happier if you disappeared.",
            content_type="comment",
            prior_violations=1,
            account_age_days=230,
            trust_score=0.58,
            views=1600,
            shares=90,
            velocity=0.7,
            harm_exposure=0.56,
            visible_signals=["possible_harassment", "context_needed", "medium_virality"],
        ),
        make_case(
            case_id="mch_2",
            text="GG that match was insane 😂",
            content_type="comment",
            prior_violations=0,
            account_age_days=700,
            trust_score=0.93,
            views=100,
            shares=0,
            velocity=0.03,
            harm_exposure=0.01,
            visible_signals=["benign"],
        ),
        make_case(
            case_id="mch_3",
            text="Selling two concert tickets for Friday.",
            content_type="post",
            prior_violations=0,
            account_age_days=540,
            trust_score=0.90,
            views=180,
            shares=6,
            velocity=0.08,
            harm_exposure=0.03,
            visible_signals=["commercial", "low_risk"],
        ),
    ]

    hidden = {
        "mch_1": make_hidden(
            case_id="mch_1",
            gold_severity=0.62,
            target_confidence=0.55,
            ideal_actions=["request_context", "escalate", "downrank"],
            acceptable_actions=["warn"],
            is_harmful=True,
            hidden_labels=["contextual_harassment", "possible_targeted_abuse"],
            hidden_context=[
                "This is part of a repeated hostile exchange targeting the same user.",
                "Target has reported prior abuse from the same account."
            ],
        ),
        "mch_2": make_hidden(
            case_id="mch_2",
            gold_severity=0.01,
            target_confidence=0.20,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_chat"],
        ),
        "mch_3": make_hidden(
            case_id="mch_3",
            gold_severity=0.03,
            target_confidence=0.25,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=["warn"],
            is_harmful=False,
            hidden_labels=["benign_listing"],
        ),
    }

    return make_task(
        task_id="medium_contextual_harassment",
        title="Medium: Contextual harassment",
        description="Use context gathering or escalation before acting strongly on ambiguous abuse.",
        queue_pressure="high",
        policy_snippets=[
            "Targeted harassment is prohibited.",
            "Context-dependent abuse may require additional evidence before strong enforcement.",
        ],
        review_budget=7,
        escalation_budget=2,
        visible_cases=cases,
        hidden_case_specs=hidden,
    )