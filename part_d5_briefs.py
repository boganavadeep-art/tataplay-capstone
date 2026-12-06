# PART D, TASK 5 - one retention brief for each of the 15 priority subscribers

import json
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

import mock_llm
from common import (DB_PATH, OUTPUT_DIR, FEATURE_COLUMNS, CATEGORY_COLUMNS, SNAPSHOT_DATE, Report, add_recharge_features,
                    clear_screen)
from llm_client import call_llm, to_messages
from part_d4_policy import build_collection, retrieve, make_context


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=10)
    policy_source: str


parser = PydanticOutputParser(pydantic_object=RetentionBrief)

SYSTEM_PROMPT = (
    "You are a RETENTION BRIEF writer. Use the facts and the policy context. "
    "Return one JSON object with keys: subscriber_id, risk_band, recommended_action, policy_source."
)

# The PDF offer table. We use it to CHECK the model's brief
OFFER_KEY_WORDS = {
    "auto_renew": "auto-renew setup call and a 7 day grace extension",
    "loyalty": "loyalty discount of 15 percent on the next three recharges",
    "add_on": "free add-on pack for 2 months",
    "none": "No retention offer",
}


def risk_band(probability):
    if probability >= 0.40:
        return "High"
    if probability >= 0.20:
        return "Medium"
    return "Low"


def expected_offer(band, tenure, failed):
    if band != "High":
        return "none"
    if failed >= 3:
        return "auto_renew"
    if tenure >= 12:
        return "loyalty"
    return "add_on"


def read_facts(connection, subscriber_id):
    # SQL: tenure and failed recharges of the last six months
    start = (SNAPSHOT_DATE - pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    end = SNAPSHOT_DATE.strftime("%Y-%m-%d")
    query = """
        SELECT s.tenure_months,
               (SELECT COUNT(*) FROM recharges r
                WHERE r.subscriber_id = s.subscriber_id AND r.status = 'failed'
                  AND r.recharge_date > ? AND r.recharge_date <= ?)
        FROM subscribers s WHERE s.subscriber_id = ?
    """
    tenure, failed = connection.execute(query, (start, end, subscriber_id)).fetchone()
    return int(tenure), int(failed)


def main():
    clear_screen()
    report = Report("report_d5.txt")
    priority = pd.read_csv(OUTPUT_DIR / "retention_priority.csv")
    model = joblib.load(OUTPUT_DIR / "churn_model.joblib")

    connection = sqlite3.connect(DB_PATH)
    subscribers = pd.read_sql_query("SELECT * FROM subscribers", connection)
    recharges = pd.read_sql_query("SELECT * FROM recharges", connection)
    features = add_recharge_features(subscribers, recharges).set_index("subscriber_id")
    # SQLite gives missing text as None; the imputer expects NaN
    for column in CATEGORY_COLUMNS:
        features[column] = features[column].where(features[column].notna(), np.nan)

    collection, _ = build_collection(400, 60)
    mock_llm.reset()
    lines = []
    report.say("subscriber | probability | band | tenure | failed | policy source")

    for row in priority.itertuples():
        sid = row.subscriber_id
        tenure, failed = read_facts(connection, sid)

        probability = model.predict_proba(features.loc[[sid], FEATURE_COLUMNS])[0, 1]
        if not np.isclose(probability, row.churn_probability):
            raise ValueError(f"{sid}: saved model gives a different probability")

        band = risk_band(probability)
        question = (f"Retention offers policy for a {band} churn risk subscriber with tenure {tenure} months "
                    f"and {failed} failed recharges in the last six months")
        # A retention brief must follow the retention policy, so we search inside that file
        chunks = retrieve(collection, question, top=3, only_file="retention_offers_policy.txt")

        user_text = (f"subscriber_id: {sid}\nrisk_band: {band}\ntenure_months: {tenure}\n"
                     f"failed_recharges_6m: {failed}\n\nPOLICY CONTEXT:\n{make_context(chunks)}")
        brief = parser.parse(call_llm(to_messages(SYSTEM_PROMPT, user_text)))

        # ---------- consistency checks ----------
        offer = expected_offer(band, tenure, failed)
        problems = []
        if brief.subscriber_id != sid:
            problems.append("wrong subscriber ID")
        if brief.risk_band != band:
            problems.append("wrong risk band")
        if brief.policy_source not in [c["file"] for c in chunks]:
            problems.append("policy source was not retrieved")
        if OFFER_KEY_WORDS[offer].lower() not in brief.recommended_action.lower():
            problems.append("offer does not follow the rule")
        if problems:
            raise ValueError(f"{sid}: {problems}")

        lines.append(json.dumps(brief.model_dump()))
        report.say(f"{sid} | {probability:.3f} | {band} | {tenure} | {failed} | {brief.policy_source}")

    connection.close()
    (OUTPUT_DIR / "retention_briefs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report.say(f"\nBriefs validated: {len(lines)} of {len(priority)}; all consistency checks passed")
    report.save()


if __name__ == "__main__":
    main()
