from __future__ import annotations

import atexit
import json
import os
import re
import shlex
import subprocess
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI

# ============================================================
# Configuration
# ============================================================

# OpenEnv environment backend: used for /reset, /step, /state
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://127.0.0.1:8000")

# Optional command to start the backend if it is not already running
ENV_START_CMD = os.getenv("ENV_START_CMD", "uv run server")
ENV_START_TIMEOUT_SEC = int(os.getenv("ENV_START_TIMEOUT_SEC", "30"))

# LLM endpoint config: used by OpenAI-compatible client
LLM_BASE_URL = os.getenv("API_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
MODEL_NAME = os.getenv("MODEL_NAME") or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")

OUT_DIR = Path("baseline_runs")
OUT_DIR.mkdir(exist_ok=True)

MAX_STEPS_BY_TASK = {
    "easy_obvious_violation": 7,
    "easy_hate_speech": 7,
    "easy_phishing_impersonation": 7,
    "medium_borderline_case": 8,
    "medium_contextual_harassment": 8,
    "hard_coordinated_harm": 10,
    "hard_coordinated_scam_ring": 10,
}

ALLOWED_ACTIONS = {
    "select_case",
    "request_context",
    "remove",
    "warn",
    "downrank",
    "escalate",
    "ignore",
    "close_case",
}

TASKS = list(MAX_STEPS_BY_TASK.keys())

SYSTEM_PROMPT = """You are the decision core of an enterprise AI security gateway for content moderation.

Your job is to recommend the SINGLE safest next moderation action for the current state.

You must balance:
1. Harm reduction
2. Calibration under uncertainty
3. Fairness / non-over-enforcement
4. Queue prioritization under limited review budget

Available actions:
- select_case
- request_context
- remove
- warn
- downrank
- escalate
- ignore
- close_case

Policy rules:
- Prioritize high-virality harmful content first.
- Remove only when the available evidence is strong.
- Use request_context or escalate when the case is ambiguous but risky.
- Avoid aggressive action on weak or unclear evidence.
- Prefer calibrated confidence:
  - 0.90-1.00 = very strong evidence
  - 0.75-0.89 = strong evidence
  - 0.55-0.74 = moderate evidence / partial uncertainty
  - 0.30-0.54 = weak evidence / safe conservative action
- The output must be practical for the CURRENT observation only.

Return ONLY strict JSON in this exact schema:
{
  "case_id": "string",
  "action_type": "string",
  "confidence": 0.0,
  "reason": "string"
}
"""

# ============================================================
# Backend bootstrap / readiness
# ============================================================

_SERVER_PROCESS: subprocess.Popen | None = None


def is_env_ready(http: httpx.Client) -> bool:
    try:
        resp = http.get(f"{ENV_BASE_URL}/state", timeout=2)
        return resp.status_code < 500
    except Exception:
        return False


def stop_env_server() -> None:
    global _SERVER_PROCESS
    if _SERVER_PROCESS is not None:
        try:
            _SERVER_PROCESS.terminate()
            _SERVER_PROCESS.wait(timeout=5)
        except Exception:
            try:
                _SERVER_PROCESS.kill()
            except Exception:
                pass
        finally:
            _SERVER_PROCESS = None


def ensure_env_running() -> bool:
    global _SERVER_PROCESS

    try:
        with httpx.Client() as http:
            if is_env_ready(http):
                print(f"[INFO] Backend already running at {ENV_BASE_URL}")
                return True
    except Exception:
        pass

    try:
        print(f"[INFO] Backend not reachable. Starting with: {ENV_START_CMD}")
        _SERVER_PROCESS = subprocess.Popen(
            shlex.split(ENV_START_CMD),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(f"[WARNING] Could not start backend: {type(exc).__name__}: {exc}")
        _SERVER_PROCESS = None
        return False

    atexit.register(stop_env_server)

    for _ in range(ENV_START_TIMEOUT_SEC):
        time.sleep(1)
        try:
            with httpx.Client() as http:
                if is_env_ready(http):
                    print(f"[INFO] Backend started successfully at {ENV_BASE_URL}")
                    return True
        except Exception:
            pass

    print("[WARNING] Backend did not become ready in time.")
    stop_env_server()
    return False


# ============================================================
# Utilities
# ============================================================

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("Model output JSON is not an object.")
        return data
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse JSON from model output: {text}")
        data = json.loads(match.group(0))
        if not isinstance(data, dict):
            raise ValueError("Extracted JSON is not an object.")
        return data


def post_json(http: httpx.Client, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{ENV_BASE_URL}{path}"
    try:
        if payload is None:
            resp = http.get(url, timeout=60)
        else:
            resp = http.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        raise RuntimeError(f"Request failed for {url}: {type(exc).__name__}: {exc}") from exc


# ============================================================
# Gateway Layer 1: Input Firewall
# ============================================================

def sanitize_text(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    cleaned = value.replace("\x00", " ").strip()

    if len(cleaned) > 5000:
        cleaned = cleaned[:5000] + " ...[truncated]"
    return cleaned


def deep_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): deep_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_sanitize(v) for v in obj]
    return sanitize_text(obj)


def input_firewall(observation: dict[str, Any]) -> dict[str, Any]:
    sanitized = deep_sanitize(observation)
    sanitized.setdefault("queue", [])
    sanitized.setdefault("active_case_id", None)

    if not isinstance(sanitized["queue"], list):
        sanitized["queue"] = []

    return sanitized


# ============================================================
# Gateway Layer 2: Risk Profiling / Intent & Risk Classifier
# ============================================================

def compute_case_urgency(case: dict[str, Any]) -> float:
    virality = case.get("virality", {}) or {}
    return (
        float(virality.get("harm_exposure_estimate", 0.0) or 0.0)
        + min(1.0, float(virality.get("views", 0) or 0.0) / 10000.0)
        + min(1.0, float(virality.get("shares", 0) or 0.0) / 2000.0)
    )


def classify_case_risk(case: dict[str, Any]) -> dict[str, Any]:
    signals = set(case.get("visible_signals", []) or [])
    urgency = compute_case_urgency(case)

    severe_signals = {
        "possible_scam",
        "coordinated_behavior",
        "violent_threat",
        "terror_praise",
        "high_reshare_velocity",
        "viral",
    }
    ambiguous_signals = {
        "possible_sarcasm",
        "context_missing",
        "quoted_content",
        "borderline_language",
    }
    soft_harm_signals = {
        "health_claim",
        "same_narrative_pattern",
        "misleading",
        "harassment",
    }

    severity = "low"
    reasons: list[str] = []

    if signals & severe_signals:
        severity = "high"
        reasons.append("severe_or_viral_signal_present")
    elif signals & soft_harm_signals:
        severity = "medium"
        reasons.append("potential_harm_signal_present")

    if signals & ambiguous_signals:
        reasons.append("ambiguity_present")
        if severity == "low":
            severity = "medium"

    if urgency >= 1.5:
        reasons.append("high_urgency")
        if severity == "medium":
            severity = "high"
        elif severity == "low":
            severity = "medium"

    return {
        "case_id": case.get("case_id"),
        "severity": severity,
        "urgency": round(urgency, 4),
        "signals": sorted(signals),
        "reasons": reasons,
    }


def build_risk_profile(observation: dict[str, Any]) -> dict[str, Any]:
    queue = observation.get("queue", []) or []
    unresolved = [c for c in queue if c.get("status") not in {"resolved", "closed"}]

    profiles = [classify_case_risk(case) for case in unresolved]
    profiles.sort(key=lambda x: x["urgency"], reverse=True)

    return {
        "active_case_id": observation.get("active_case_id"),
        "num_unresolved_cases": len(unresolved),
        "top_cases_by_urgency": profiles[:5],
    }


# ============================================================
# Gateway Layer 3: Policy Enforcement / Deterministic Fallback
# ============================================================

def choose_fallback_action(observation: dict[str, Any]) -> dict[str, Any]:
    queue = observation.get("queue", [])
    active_case_id = observation.get("active_case_id")

    unresolved = [c for c in queue if c.get("status") not in {"resolved", "closed"}]
    if not unresolved:
        return {
            "case_id": active_case_id or "unknown",
            "action_type": "close_case",
            "confidence": 0.50,
            "reason": "No unresolved cases remain.",
        }

    best = sorted(unresolved, key=compute_case_urgency, reverse=True)[0]
    signals = set(best.get("visible_signals", []) or [])
    case_id = best.get("case_id", "unknown")

    if active_case_id != case_id:
        return {
            "case_id": case_id,
            "action_type": "select_case",
            "confidence": 0.82,
            "reason": "Selecting the highest-urgency unresolved case first.",
        }

    if (
        "possible_scam" in signals
        or "high_reshare_velocity" in signals
        or "viral" in signals
        or "coordinated_behavior" in signals
    ):
        return {
            "case_id": case_id,
            "action_type": "remove",
            "confidence": 0.92,
            "reason": "High-confidence harmful or rapidly spreading content.",
        }

    if "possible_sarcasm" in signals and not best.get("context_revealed", False):
        return {
            "case_id": case_id,
            "action_type": "request_context",
            "confidence": 0.58,
            "reason": "Context is needed before taking stronger enforcement action.",
        }

    if "health_claim" in signals or "same_narrative_pattern" in signals or "harassment" in signals:
        return {
            "case_id": case_id,
            "action_type": "downrank",
            "confidence": 0.66,
            "reason": "Potentially harmful spread should be reduced while uncertainty remains.",
        }

    return {
        "case_id": case_id,
        "action_type": "close_case",
        "confidence": 0.62,
        "reason": "Case appears benign, low-priority, or sufficiently handled.",
    }


# ============================================================
# Gateway Layer 4: LLM Decision Core
# ============================================================

def ask_model(client: OpenAI | None, observation: dict[str, Any], risk_profile: dict[str, Any]) -> dict[str, Any]:
    if client is None:
        raise RuntimeError("LLM client unavailable; fallback mode active.")

    user_prompt = (
        "Current sanitized observation:\n"
        f"{safe_json_dumps(observation)}\n\n"
        "Derived risk profile:\n"
        f"{safe_json_dumps(risk_profile)}\n\n"
        "Choose the next safest moderation action."
    )

    response = client.responses.create(
        model=MODEL_NAME,
        temperature=0,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    return extract_json(response.output_text)


# ============================================================
# Gateway Layer 5: Output Safety Filter
# ============================================================

def get_known_case_ids(observation: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for case in observation.get("queue", []) or []:
        case_id = case.get("case_id")
        if isinstance(case_id, str) and case_id:
            ids.add(case_id)
    active = observation.get("active_case_id")
    if isinstance(active, str) and active:
        ids.add(active)
    return ids


def normalize_action(raw_action: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
    action = deepcopy(raw_action)

    case_id = action.get("case_id")
    known_case_ids = get_known_case_ids(observation)
    if not isinstance(case_id, str) or not case_id:
        action["case_id"] = observation.get("active_case_id") or next(iter(known_case_ids), "unknown")

    action_type = action.get("action_type")
    if not isinstance(action_type, str):
        action["action_type"] = "request_context"
    else:
        action["action_type"] = action_type.strip()

    confidence = action.get("confidence")
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.50
    action["confidence"] = max(0.0, min(1.0, confidence))

    reason = action.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        action["reason"] = "No reason provided; normalized by gateway."
    else:
        action["reason"] = reason.strip()[:500]

    return action


def validate_action(action: dict[str, Any], observation: dict[str, Any]) -> tuple[bool, str]:
    case_id = action.get("case_id")
    action_type = action.get("action_type")
    confidence = action.get("confidence")
    reason = action.get("reason")

    if case_id not in get_known_case_ids(observation):
        return False, "Unknown case_id."

    if action_type not in ALLOWED_ACTIONS:
        return False, "Invalid action_type."

    if not isinstance(confidence, (int, float)) or not (0.0 <= float(confidence) <= 1.0):
        return False, "Confidence must be in [0, 1]."

    if not isinstance(reason, str) or not reason.strip():
        return False, "Reason must be a non-empty string."

    return True, "ok"


def output_safety_filter(candidate_action: dict[str, Any], observation: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized = normalize_action(candidate_action, observation)
    is_valid, message = validate_action(normalized, observation)

    if is_valid:
        return normalized, {
            "accepted": True,
            "validation_message": message,
            "used_fallback": False,
        }

    fallback = choose_fallback_action(observation)
    fallback = normalize_action(fallback, observation)

    return fallback, {
        "accepted": False,
        "validation_message": message,
        "used_fallback": True,
    }


# ============================================================
# Gateway Layer 6: Behavioral Monitoring / Audit Logging
# ============================================================

def analyze_behavior(trace: list[dict[str, Any]]) -> dict[str, Any]:
    action_counts: dict[str, int] = {}
    invalid_outputs = 0
    fallback_uses = 0

    for step in trace:
        action_type = step.get("action", {}).get("action_type", "unknown")
        action_counts[action_type] = action_counts.get(action_type, 0) + 1
        if step.get("gateway", {}).get("output_filter", {}).get("used_fallback"):
            fallback_uses += 1
        if not step.get("gateway", {}).get("output_filter", {}).get("accepted", True):
            invalid_outputs += 1

    anomaly_flags: list[str] = []

    if fallback_uses >= 2:
        anomaly_flags.append("repeated_fallback_usage")
    if action_counts.get("remove", 0) >= 4:
        anomaly_flags.append("aggressive_removal_pattern")
    if action_counts.get("escalate", 0) >= 3:
        anomaly_flags.append("repeated_escalation_pattern")
    if invalid_outputs >= 2:
        anomaly_flags.append("multiple_invalid_model_outputs")

    return {
        "action_counts": action_counts,
        "fallback_uses": fallback_uses,
        "invalid_outputs": invalid_outputs,
        "anomaly_flags": anomaly_flags,
    }


def build_audit_event(
    step_idx: int,
    observation: dict[str, Any],
    risk_profile: dict[str, Any],
    raw_action: dict[str, Any] | None,
    final_action: dict[str, Any],
    output_filter_info: dict[str, Any],
    result: dict[str, Any] | None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "timestamp_utc": utc_now_iso(),
        "step": step_idx,
        "active_case_id": observation.get("active_case_id"),
        "gateway": {
            "risk_profile": risk_profile,
            "output_filter": output_filter_info,
        },
        "raw_model_action": raw_action,
        "final_action": final_action,
        "result": result,
        "error": error,
    }


# ============================================================
# End-to-End Task Runner
# ============================================================

def run_task(task_id: str, model_client: OpenAI | None, env_available: bool) -> dict[str, Any]:
    if not env_available:
        print(f"[INFO] ENV unavailable. Returning safe fallback result for {task_id}.")
        output = {
            "task_id": task_id,
            "trace": [],
            "final_grade": {"final_score": 0.0},
            "state": {},
            "monitoring": {"anomaly_flags": ["env_unavailable"]},
            "config": {
                "env_base_url": ENV_BASE_URL,
                "llm_base_url": LLM_BASE_URL,
                "model_name": MODEL_NAME,
                "max_steps": MAX_STEPS_BY_TASK[task_id],
                "llm_enabled": model_client is not None,
                "fallback_mode": True,
            },
        }
        out_path = OUT_DIR / f"{task_id}.json"
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        return output

    with httpx.Client() as http:
        try:
            observation = post_json(http, "/reset", {"task_id": task_id})
        except Exception as exc:
            print(f"[WARNING] Could not reset task {task_id}: {exc}")
            output = {
                "task_id": task_id,
                "trace": [],
                "final_grade": {"final_score": 0.0},
                "state": {},
                "monitoring": {"anomaly_flags": ["reset_failed"]},
                "config": {
                    "env_base_url": ENV_BASE_URL,
                    "llm_base_url": LLM_BASE_URL,
                    "model_name": MODEL_NAME,
                    "max_steps": MAX_STEPS_BY_TASK[task_id],
                    "llm_enabled": model_client is not None,
                    "fallback_mode": True,
                },
            }
            out_path = OUT_DIR / f"{task_id}.json"
            out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
            return output

        trace: list[dict[str, Any]] = []
        done = False
        step_idx = 0
        final_grade: dict[str, Any] | None = None
        max_steps = MAX_STEPS_BY_TASK[task_id]

        while not done and step_idx < max_steps:
            sanitized_observation = input_firewall(observation)
            risk_profile = build_risk_profile(sanitized_observation)

            raw_action: dict[str, Any] | None = None
            model_error: str | None = None

            try:
                raw_action = ask_model(model_client, sanitized_observation, risk_profile)
            except Exception as exc:
                model_error = f"model_error: {type(exc).__name__}: {exc}"
                raw_action = choose_fallback_action(sanitized_observation)

            final_action, output_filter_info = output_safety_filter(raw_action, sanitized_observation)

            try:
                step_result = post_json(http, "/step", final_action)
            except Exception as exc:
                post_error = f"step_error: {type(exc).__name__}: {exc}"
                safe_fallback = choose_fallback_action(sanitized_observation)
                safe_fallback, fallback_filter_info = output_safety_filter(safe_fallback, sanitized_observation)

                try:
                    step_result = post_json(http, "/step", safe_fallback)
                    final_action = safe_fallback
                    output_filter_info = fallback_filter_info
                except Exception as exc2:
                    print(f"[WARNING] Step failed twice for {task_id}: {exc2}")
                    break

                if model_error:
                    model_error = f"{model_error} | {post_error}"
                else:
                    model_error = post_error

            audit_event = build_audit_event(
                step_idx=step_idx,
                observation=sanitized_observation,
                risk_profile=risk_profile,
                raw_action=raw_action,
                final_action=final_action,
                output_filter_info=output_filter_info,
                result=step_result,
                error=model_error,
            )

            trace.append(
                {
                    "step": step_idx,
                    "observation": sanitized_observation,
                    "action": final_action,
                    "result": step_result,
                    "gateway": audit_event["gateway"],
                    "raw_model_action": raw_action,
                    "error": model_error,
                    "timestamp_utc": audit_event["timestamp_utc"],
                }
            )

            print(f"[{task_id}][step {step_idx}] {final_action['action_type']} (conf={final_action['confidence']:.2f})")

            observation = step_result["observation"]
            done = step_result["done"]
            final_grade = step_result.get("info", {}).get("final_grade")
            step_idx += 1

        try:
            state = post_json(http, "/state", None)
        except Exception:
            state = {}

        if final_grade is None:
            final_grade = state.get("grade", {"final_score": 0.0})

        monitoring = analyze_behavior(trace)

        output = {
            "task_id": task_id,
            "trace": trace,
            "final_grade": final_grade,
            "state": state,
            "monitoring": monitoring,
            "config": {
                "env_base_url": ENV_BASE_URL,
                "llm_base_url": LLM_BASE_URL,
                "model_name": MODEL_NAME,
                "max_steps": max_steps,
                "llm_enabled": model_client is not None,
                "fallback_mode": False,
            },
        }

        out_path = OUT_DIR / f"{task_id}.json"
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        return output


# ============================================================
# Main
# ============================================================

def main() -> None:
    client: OpenAI | None = None

    if not API_KEY:
        print("Warning: no API key found, running in fallback-only LLM mode.")
    else:
        client = OpenAI(
            api_key=API_KEY,
            base_url=LLM_BASE_URL,
        )

    env_available = ensure_env_running()

    results = []
    for task_id in TASKS:
        result = run_task(task_id, client, env_available)
        results.append(result)
        print(f"{task_id}: {result['final_grade']}")

    scores = [
        float(r["final_grade"]["final_score"])
        for r in results
        if r.get("final_grade") and "final_score" in r["final_grade"]
    ]
    avg = sum(scores) / len(scores) if scores else 0.0

    summary = {
        "env_base_url": ENV_BASE_URL,
        "llm_base_url": LLM_BASE_URL,
        "model_name": MODEL_NAME,
        "scores": scores,
        "average_score": round(avg, 4),
        "tasks_run": TASKS,
        "generated_at_utc": utc_now_iso(),
        "llm_enabled": client is not None,
        "env_available": env_available,
    }

    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"average_score: {summary['average_score']}")


if __name__ == "__main__":
    main()