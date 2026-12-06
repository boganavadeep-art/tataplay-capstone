# common.py - small things that every Part uses
# We write them here only once, then we "import" them in other files (REUSABLE FUNCTIONS)

import os
from pathlib import Path

import pandas as pd

# ------------------------------  FILE PATHS  ------------------------------
BASE_DIR = Path(__file__).resolve().parent    # folder where this file is present
RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"
POLICY_DIR = BASE_DIR / "data" / "policies"
DB_PATH = BASE_DIR / "data" / "tataplay.db"
SQL_PATH = BASE_DIR / "sql" / "queries.sql"
OUTPUT_DIR = BASE_DIR / "outputs"

# exist_ok=True means: if the folder is already there, don't give error
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

SNAPSHOT_DATE = pd.Timestamp("2026-03-31")    # last day of the data we are allowed to see

# ------------------------------  FEATURE LISTS  ------------------------------
NUMBER_COLUMNS = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
                  "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
                  "channels_watched", "support_calls_90d",
                  "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORY_COLUMNS = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURE_COLUMNS = NUMBER_COLUMNS + CATEGORY_COLUMNS

# These two are known only AFTER prediction time, so we never use them as features
LEAKAGE_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]


def clear_screen():
    # Clears the VS Code terminal on Windows
    if os.name == "nt":
        os.system("cls")


def heading(text):
    print()
    print("-" * 30, text, "-" * 30)


def check(name, actual, expected):
    # Compare our answer with the PDF reference value
    status = "OK" if actual == expected else "NOT MATCHING"
    print(f"{name}: {actual} (expected {expected}) -> {status}")


def add_recharge_features(subscribers, recharges):
    # Part B function: adds n_success_6m, n_failed_6m and recency_days
    # Part D also calls this same function
    recharges = recharges.copy()
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])
    recharges = recharges[recharges["recharge_date"] <= SNAPSHOT_DATE]    # no future data
    six_months_start = SNAPSHOT_DATE - pd.DateOffset(months=6)
    recharges = recharges[recharges["recharge_date"] > six_months_start]

    success = recharges[recharges["status"] == "success"]
    failed = recharges[recharges["status"] == "failed"]

    table = subscribers.copy()
    ids = table["subscriber_id"]
    table["n_success_6m"] = ids.map(success.groupby("subscriber_id").size()).fillna(0).astype(int)
    table["n_failed_6m"] = ids.map(failed.groupby("subscriber_id").size()).fillna(0).astype(int)
    last_success = success.groupby("subscriber_id")["recharge_date"].max()
    # If there is no successful recharge, recency stays missing (imputer fills it later)
    table["recency_days"] = (SNAPSHOT_DATE - pd.to_datetime(ids.map(last_success))).dt.days
    return table


class Report:
    # Prints a line AND remembers it, so update_readme.py can copy real results into README.md
    def __init__(self, file_name):
        self.path = OUTPUT_DIR / file_name
        self.lines = []

    def say(self, *values):
        text = " ".join(str(value) for value in values)
        print(text)
        self.lines.append(text)

    def save(self):
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")
