# FINAL VERIFICATION - run this after all other scripts

import json
import sqlite3

import joblib
import pandas as pd

from common import BASE_DIR, DB_PATH, OUTPUT_DIR, CLEAN_DIR, clear_screen

RESULTS = []


def test(name, condition):
    try:
        passed = bool(condition())
    except Exception as error:          # a missing file should show FAIL, not crash
        passed = False
        name = f"{name}  ({type(error).__name__}: run the earlier scripts)"
    RESULTS.append(passed)
    print("PASS" if passed else "FAIL", "-", name)


def csv(name):
    return pd.read_csv(OUTPUT_DIR / name)


def jsonl(name):
    return [json.loads(line) for line in (OUTPUT_DIR / name).read_text(encoding="utf-8").splitlines()]


def table_count(table):
    connection = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    connection.close()
    return count


def extraction_counts():
    rows = jsonl("ticket_extractions.jsonl")
    first = sum(r["status"] == "valid" and r["attempts"] == 1 for r in rows)
    retry = sum(r["status"] == "valid" and r["attempts"] == 2 for r in rows)
    manual = sum(r["status"] == "manual_review" for r in rows)
    return (len(rows), first, retry, manual)


def correct(column):
    data = csv("ticket_classification.csv")
    return int((data[column] == data["true_category"]).sum())


def main():
    clear_screen()
    for name in ["generate_data.py", "mock_llm.py", "requirements.txt", ".gitignore", "README.md",
                 "sql/queries.sql"]:
        test(f"{name} exists", lambda: (BASE_DIR / name).exists())
    for name in ["subscribers.csv", "recharges.csv", "plans.csv"]:
        test(f"data/clean/{name} exists", lambda: (CLEAN_DIR / name).exists())
    test("database subscribers = 2400", lambda: table_count("subscribers") == 2400)
    test("database recharges = 12985", lambda: table_count("recharges") == 12985)
    test("database plans = 6", lambda: table_count("plans") == 6)
    test("churn_model.joblib loads", lambda: joblib.load(OUTPUT_DIR / "churn_model.joblib") is not None)
    test("test_scores.csv = 480 rows", lambda: len(csv("test_scores.csv")) == 480)
    test("segments.csv = 2400 rows", lambda: len(csv("segments.csv")) == 2400)
    test("retention_priority.csv = 15 rows", lambda: len(csv("retention_priority.csv")) == 15)
    test("at least 9 of the top 15 churned", lambda: csv("retention_priority.csv")["churned"].sum() >= 9)
    test("ticket_classification.csv = 146 rows", lambda: len(csv("ticket_classification.csv")) == 146)
    test("zero-shot correct = 123", lambda: correct("zero_shot") == 123)
    test("few-shot correct = 142", lambda: correct("few_shot") == 142)
    test("extraction 150 / 118 / 28 / 4", lambda: extraction_counts() == (150, 118, 28, 4))
    test("rag_eval.csv = 16 rows", lambda: len(csv("rag_eval.csv")) == 16)
    test("all 12 answerable questions have the right file in top 3",
         lambda: csv("rag_eval.csv")["file_in_top3"].sum() == 12)
    test("retention_briefs.jsonl = 15 briefs", lambda: len(jsonl("retention_briefs.jsonl")) == 15)
    print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed")


if __name__ == "__main__":
    main()
