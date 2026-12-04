"""copilot.py -- Part D Task 5: End-to-End Retention Brief Copilot."""
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, ValidationError

import mock_llm
from features import ALL_FEATURES, build_feature_table
from llm_client import call_llm, get_client_stats, reset_client_stats
from policy_rag import PolicyRetriever

DB_PATH = os.path.join("data", "tataplay.db")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"

_CACHE: dict = {}


class RetentionBrief(BaseModel):
    """Validated retention action brief grounded in company policy."""

    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _get_resources() -> dict:
    """Lazy-load shared model, priority list, segments, and policy retriever."""
    if not _CACHE:
        _CACHE["model"] = joblib.load(os.path.join(OUT_DIR, "churn_model.joblib"))
        _CACHE["priority"] = pd.read_csv(os.path.join(OUT_DIR, "retention_priority.csv"))
        _CACHE["segments"] = pd.read_csv(os.path.join(OUT_DIR, "segments.csv"))
        _CACHE["retriever"] = PolicyRetriever(POL_DIR, size=400, overlap=60)
        _CACHE["policy_files"] = {
            os.path.basename(p)
            for p in os.listdir(POL_DIR)
            if p.endswith(".txt")
        }
    return _CACHE


def derive_risk_band(prob: float) -> str:
    """Map predicted churn probability to High / Medium / Low risk band."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def build_brief(subscriber_id: str) -> dict:
    """Build and validate a policy-grounded retention brief for one subscriber."""
    res = _get_resources()
    model = res["model"]
    priority_df = res["priority"]
    segments_df = res["segments"]
    retriever = res["retriever"]
    valid_policy_files = res["policy_files"]

    # (i) Read subscriber, tenure_months, and n_failed_6m from SQLite using SQL
    with sqlite3.connect(DB_PATH) as conn:
        sub_row = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        rech_rows = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= '2026-03-31'",
            conn,
            params=(subscriber_id,),
        )
        sql_summary = pd.read_sql_query(
            """
            SELECT
                s.tenure_months,
                COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r
                ON s.subscriber_id = r.subscriber_id
                AND r.recharge_date <= '2026-03-31'
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id, s.tenure_months
            """,
            conn,
            params=(subscriber_id,),
        )

    assert len(sub_row) == 1, f"Expected 1 subscriber row for {subscriber_id}"
    tenure_months = int(sql_summary.loc[0, "tenure_months"])
    n_failed = int(sql_summary.loc[0, "n_failed_6m"])

    # Convert None -> NaN inside build_feature_table and build full feature row
    sub_row = sub_row.replace({None: np.nan})
    feat_df = build_feature_table(sub_row, rech_rows)

    # (ii) Check stored churn_probability vs re-scored model probability
    prio_match = priority_df[priority_df["subscriber_id"] == subscriber_id]
    prob_rescore = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    if len(prio_match) == 1:
        prob_file = float(prio_match.iloc[0]["churn_probability"])
        assert abs(prob_file - prob_rescore) < 1e-4, (
            f"Probability mismatch for {subscriber_id}: file={prob_file}, rescore={prob_rescore}"
        )
        churn_prob = prob_file
    else:
        churn_prob = prob_rescore

    risk_band = derive_risk_band(churn_prob)

    # (iii) Segment name from outputs/segments.csv
    seg_match = segments_df[segments_df["subscriber_id"] == subscriber_id]
    segment_name = str(seg_match.iloc[0]["segment_name"])

    # (iv) Retrieve top-3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    hits = retriever.retrieve(query, k=3)
    policy_context = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)

    # (v) Call LLM with RETENTION BRIEF prompt
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_msg = (
        "RETENTION BRIEF. You are Tata Play's retention specialist. "
        "Reply with one JSON object only, using only the policy context below.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{policy_context}"
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    # (vi) Validate with Pydantic + consistency checks + retry
    brief_obj = None
    last_err = None
    for attempt in range(3):
        raw_reply = call_llm(messages)
        try:
            candidate = parser.parse(raw_reply)
            if candidate.subscriber_id != subscriber_id:
                raise ValueError(f"subscriber_id mismatch: {candidate.subscriber_id} != {subscriber_id}")
            if candidate.risk_band != risk_band:
                raise ValueError(f"risk_band mismatch: {candidate.risk_band} != {risk_band}")
            if candidate.policy_source not in valid_policy_files:
                raise ValueError(f"Invalid policy_source: {candidate.policy_source}")
            brief_obj = candidate
            break
        except (OutputParserException, ValidationError, ValueError) as exc:
            last_err = exc
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to build valid retention brief for {subscriber_id}: {last_err}")

    facts = {
        "subscriber_id": subscriber_id,
        "churn_probability": round(churn_prob, 6),
        "risk_band": risk_band,
        "tenure_months": tenure_months,
        "failed_recharges_6m": n_failed,
        "segment": segment_name,
    }
    return {"facts": facts, "brief": json.loads(brief_obj.model_dump_json())}


def main() -> None:
    res = _get_resources()
    priority_df = res["priority"]

    mock_llm.reset()
    reset_client_stats()

    out_path = os.path.join(OUT_DIR, "retention_briefs.jsonl")
    results = []
    with open(out_path, "w", encoding="utf-8") as f:
        for sid in priority_df["subscriber_id"]:
            item = build_brief(sid)
            results.append(item)
            f.write(json.dumps(item) + "\n")

    stats = get_client_stats()
    print("=== TASK 5: RETENTION BRIEFS ===")
    print(f"Generated and validated {len(results)}/15 briefs (rate_limits_recovered={stats['retries']}).")
    bands = pd.Series([r["brief"]["risk_band"] for r in results]).value_counts()
    actions = pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts()
    sources = pd.Series([r["brief"]["policy_source"] for r in results]).value_counts()
    print("\nRisk band counts:")
    print(bands.to_string())
    print("\nRecommended action counts:")
    print(actions.to_string())
    print("\nPolicy source counts:")
    print(sources.to_string())
    print("\nBrief details:")
    for r in results:
        f_ = r["facts"]
        b_ = r["brief"]
        print(
            f"  {f_['subscriber_id']} | prob={f_['churn_probability']:.4f} | band={b_['risk_band']:6s} | "
            f"tenure={f_['tenure_months']:2d} | fails={f_['failed_recharges_6m']} | "
            f"action={b_['recommended_action']}"
        )
    print(f"\nWrote {out_path}.")


if __name__ == "__main__":
    main()
