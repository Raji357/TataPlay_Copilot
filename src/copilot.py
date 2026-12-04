
import json
import sqlite3
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.features import build_features
from src.llm_client import call_llm
from src.rag_policy_assistant import create_collection, retrieve


# ==========================================
# PROJECT PATHS AND SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "data" / "tataplay.db"
OUTPUT_DIR = BASE_DIR / "outputs"

PRIORITY_FILE = OUTPUT_DIR / "retention_priority.csv"
SEGMENTS_FILE = OUTPUT_DIR / "segments.csv"
MODEL_FILE = OUTPUT_DIR / "churn_model.joblib"
BRIEFS_FILE = OUTPUT_DIR / "retention_briefs.jsonl"

POLICY_DIR = BASE_DIR / "data" / "policies"

CUTOFF_DATE = pd.Timestamp("2026-03-31")

# Cache policy collection so it is created only once
_POLICY_CLIENT = None
_POLICY_COLLECTION = None


# ==========================================
# RETENTION BRIEF OUTPUT SCHEMA
# ==========================================

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# ==========================================
# FETCH SUBSCRIBER DATA FROM SQLITE
# ==========================================

def get_subscriber_features(subscriber_id):

    conn = sqlite3.connect(DB_PATH)

    try:
        subscriber_df = pd.read_sql_query(
            """
            SELECT *
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,)
        )

        recharge_df = pd.read_sql_query(
            """
            SELECT subscriber_id, recharge_date, status
            FROM recharges
            WHERE subscriber_id = ?
            """,
            conn,
            params=(subscriber_id,)
        )

    finally:
        conn.close()

    if subscriber_df.empty:
        raise ValueError(
            f"Subscriber not found: {subscriber_id}"
        )

    feature_df = build_features(
        subscriber_df,
        recharge_df,
        cutoff_date=CUTOFF_DATE
    )

    return feature_df


# ==========================================
# DETERMINE CUSTOMER RISK BAND
# ==========================================

def get_risk_band(churn_probability):

    if churn_probability >= 0.40:
        return "High"

    elif churn_probability >= 0.20:
        return "Medium"

    return "Low"


# ==========================================
# RE-SCORE SUBSCRIBER USING CHURN MODEL
# ==========================================

def verify_churn_probability(feature_df, saved_probability):

    model = joblib.load(MODEL_FILE)

    feature_df = feature_df.replace({None: np.nan})

    model_features = [
        "tenure_months",
        "age",
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
        "city",
        "plan_id",
        "payment_mode",
        "auto_renew",
    ]

    X = feature_df[model_features]

    probability = model.predict_proba(X)[0][1]

    if round(probability, 4) != round(saved_probability, 4):
        raise AssertionError(
            f"Probability mismatch! "
            f"Saved={saved_probability:.4f}, "
            f"Recalculated={probability:.4f}"
        )

    return probability


# ==========================================
# GET CUSTOMER SEGMENT
# ==========================================

def get_subscriber_segment(subscriber_id):

    segments_df = pd.read_csv(SEGMENTS_FILE)

    subscriber_segment = segments_df[
        segments_df["subscriber_id"] == subscriber_id
    ]

    if subscriber_segment.empty:
        raise ValueError(
            f"Segment not found for subscriber: {subscriber_id}"
        )

    return subscriber_segment.iloc[0]["segment_name"]


# ==========================================
# CREATE POLICY COLLECTION ONCE
# ==========================================

def get_policy_collection():

    global _POLICY_CLIENT, _POLICY_COLLECTION

    if _POLICY_COLLECTION is None:
        _POLICY_CLIENT, _POLICY_COLLECTION = create_collection()

    return _POLICY_COLLECTION


# ==========================================
# RETRIEVE TOP 3 RETENTION POLICY CHUNKS
# ==========================================

def get_policy_context(risk_band, tenure_months, n_failed):

    collection = get_policy_collection()

    question = (
        f"retention offer for a {risk_band} risk subscriber "
        f"with {tenure_months} months tenure and "
        f"{n_failed} failed recharges"
    )

    results = retrieve(
        collection,
        question,
        top_k=3
    )

    return results


# ==========================================
# FORMAT RETRIEVED POLICY CONTEXT
# ==========================================

def format_policy_context(results):

    context_parts = []

    for item in results:
        context_parts.append(
            f"[{item['source']}]\n"
            f"{item['document']}"
        )

    return "\n\n".join(context_parts)


# ==========================================
# GENERATE RETENTION BRIEF USING LLM
# ==========================================

def generate_retention_brief(
    subscriber_id,
    risk_band,
    tenure_months,
    n_failed,
    segment,
    policy_context
):

    system_prompt = """
You are a Tata Play customer retention assistant.

Your response must start with RETENTION BRIEF.
Return ONLY valid JSON.
Use ONLY the facts and policy context provided.
Do not invent offers, discounts, or policy details.

Follow these retention rules:

1. High risk with 3 or more failed recharges:
   Recommend an auto-renew setup call and grace extension.

2. High risk with tenure of 12 months or more:
   Recommend a 15% loyalty discount.

3. Other High risk subscribers:
   Recommend a free add-on pack for 2 months.

4. Medium or Low risk subscribers:
   Recommend no offer.

Use retention_offers_policy.txt as the policy source.

Return these JSON fields:
subscriber_id, risk_band, recommended_action, policy_source.
"""

    user_prompt = f"""
FACTS:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure_months}
failed_recharges_6m: {n_failed}

segment: {segment}

POLICY CONTEXT:
{policy_context}
"""

    response = call_llm(
    [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]
)

    return response, user_prompt


# ==========================================
# VALIDATE LLM RESPONSE
# ==========================================

def validate_retention_brief(
    response,
    subscriber_id,
    risk_band
):

    start = response.find("{")
    end = response.rfind("}") + 1

    if start == -1 or end == 0:
        raise ValueError("No valid JSON found in LLM response")

    json_text = response[start:end]

    brief = RetentionBrief.model_validate_json(json_text)

    if brief.subscriber_id != subscriber_id:
        raise ValueError("Subscriber ID mismatch")

    if brief.risk_band != risk_band:
        raise ValueError("Risk band mismatch")

    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Invalid policy source")

    if not (POLICY_DIR / brief.policy_source).is_file():
        raise ValueError("Policy source file does not exist")

    return brief


# ==========================================
# PARSE AND RETRY RETENTION BRIEF
# ==========================================

def parse_with_retry(
    response,
    subscriber_id,
    risk_band,
    user_prompt
):

    for attempt in range(2):

        try:
            return validate_retention_brief(
                response,
                subscriber_id,
                risk_band
            )

        except Exception as error:

            if attempt == 1:
                raise ValueError(
                    f"Retention brief validation failed: {error}"
                )

            retry_prompt = f"""
Your previous response was invalid.

Validation error:
{error}

Return ONLY valid JSON with these fields:
subscriber_id, risk_band, recommended_action, policy_source.

Use exactly:
subscriber_id: {subscriber_id}
risk_band: {risk_band}
policy_source: retention_offers_policy.txt

Original request:
{user_prompt}
"""

            response = call_llm(
    [
        {
            "role": "system",
            "content": "Return only valid JSON. Do not invent facts."
        },
        {
            "role": "user",
            "content": retry_prompt
        }
    ]
)


# ==========================================
# BUILD ONE SUBSCRIBER RETENTION BRIEF
# ==========================================

def build_brief(subscriber_id):

    priority_df = pd.read_csv(PRIORITY_FILE)

    subscriber_row = priority_df[
        priority_df["subscriber_id"] == subscriber_id
    ]

    if subscriber_row.empty:
        raise ValueError(
            f"Subscriber {subscriber_id} not found in priority file"
        )

    saved_probability = float(
        subscriber_row.iloc[0]["churn_probability"]
    )

    feature_df = get_subscriber_features(subscriber_id)

    tenure_months = int(
        feature_df.iloc[0]["tenure_months"]
    )

    n_failed = int(
        feature_df.iloc[0]["n_failed_6m"]
    )

    actual_probability = verify_churn_probability(
        feature_df,
        saved_probability
    )

    risk_band = get_risk_band(actual_probability)

    segment = get_subscriber_segment(subscriber_id)

    results = get_policy_context(
        risk_band,
        tenure_months,
        n_failed
    )

    policy_context = format_policy_context(results)

    response, user_prompt = generate_retention_brief(
        subscriber_id,
        risk_band,
        tenure_months,
        n_failed,
        segment,
        policy_context
    )

    brief = parse_with_retry(
        response,
        subscriber_id,
        risk_band,
        user_prompt
    )

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(actual_probability, 4),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment
    }

    return {
        "facts": facts,
        "brief": brief.model_dump()
    }


# ==========================================
# RUN FOR FIRST 15 PRIORITY SUBSCRIBERS
# ==========================================

def main():

    print("=" * 55)
    print("TATA PLAY RETENTION COPILOT")
    print("=" * 55)

    priority_df = pd.read_csv(PRIORITY_FILE)

    subscriber_ids = (
        priority_df.head(15)["subscriber_id"].tolist()
    )

    all_results = []

    for index, subscriber_id in enumerate(subscriber_ids, start=1):

        print(
            f"\nProcessing {index}/15: {subscriber_id}"
        )

        try:
            result = build_brief(subscriber_id)

            all_results.append(result)

            print(
                "Risk:",
                result["brief"]["risk_band"]
            )

            print(
                "Action:",
                result["brief"]["recommended_action"]
            )

            print("Status: SUCCESS")

        except Exception as error:

            print("Status: FAILED")
            print("Error:", error)

    with open(BRIEFS_FILE, "w", encoding="utf-8") as file:

        for result in all_results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 55)
    print("RETENTION BRIEF SUMMARY")
    print("=" * 55)

    print("Successful briefs:", len(all_results))
    print("Expected briefs:", len(subscriber_ids))

    if all_results:

        risk_counts = {}
        action_counts = {}

        for result in all_results:

            risk = result["brief"]["risk_band"]
            action = result["brief"]["recommended_action"]

            risk_counts[risk] = risk_counts.get(risk, 0) + 1
            action_counts[action] = action_counts.get(action, 0) + 1

        print("\nRisk band counts:")
        for risk, count in risk_counts.items():
            print(f"{risk}: {count}")

        print("\nRecommended action counts:")
        for action, count in action_counts.items():
            print(f"{action}: {count}")

    print("\nSaved output to:", BRIEFS_FILE)


if __name__ == "__main__":
    main()
