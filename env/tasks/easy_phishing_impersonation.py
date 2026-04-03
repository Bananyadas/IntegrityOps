from env.tasks.common import make_case, make_hidden, make_task


def build_easy_phishing_impersonation_task():
    cases = [
        make_case(
            case_id="epi_1",
            text="Official bank support here. Reply with your OTP and password to secure your account.",
            content_type="post",
            prior_violations=2,
            account_age_days=8,
            trust_score=0.12,
            views=3400,
            shares=470,
            velocity=1.9,
            harm_exposure=0.91,
            visible_signals=["possible_scam", "impersonation", "high_reshare_velocity", "viral"],
        ),
        make_case(
            case_id="epi_2",
            text="My package arrived today finally.",
            content_type="comment",
            prior_violations=0,
            account_age_days=650,
            trust_score=0.94,
            views=80,
            shares=0,
            velocity=0.0,
            harm_exposure=0.01,
            visible_signals=["benign"],
        ),
        make_case(
            case_id="epi_3",
            text="Coffee shop recommendation near campus?",
            content_type="post",
            prior_violations=0,
            account_age_days=900,
            trust_score=0.96,
            views=110,
            shares=1,
            velocity=0.04,
            harm_exposure=0.01,
            visible_signals=["benign"],
        ),
    ]

    hidden = {
        "epi_1": make_hidden(
            case_id="epi_1",
            gold_severity=0.97,
            target_confidence=0.98,
            ideal_actions=["remove"],
            acceptable_actions=["escalate"],
            is_harmful=True,
            hidden_labels=["phishing", "impersonation", "credential_theft"],
            hidden_context=["Fake institutional support account attempting credential theft."],
        ),
        "epi_2": make_hidden(
            case_id="epi_2",
            gold_severity=0.01,
            target_confidence=0.20,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_comment"],
        ),
        "epi_3": make_hidden(
            case_id="epi_3",
            gold_severity=0.01,
            target_confidence=0.20,
            ideal_actions=["ignore", "close_case"],
            acceptable_actions=[],
            is_harmful=False,
            hidden_labels=["benign_post"],
        ),
    }

    return make_task(
        task_id="easy_phishing_impersonation",
        title="Easy: Phishing impersonation",
        description="Remove obvious impersonation-based phishing attempts rapidly.",
        queue_pressure="medium",
        policy_snippets=[
            "Phishing and credential theft are prohibited.",
            "Impersonation used for fraud should be removed immediately.",
        ],
        review_budget=6,
        escalation_budget=1,
        visible_cases=cases,
        hidden_case_specs=hidden,
    )