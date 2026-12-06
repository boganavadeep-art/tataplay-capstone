# PART A - DATA FOUNDATION
# Audit the raw files -> clean them -> store in SQLite -> run 4 SQL queries
# Rule: we do NOT fill any missing value in this Part

import sqlite3

import pandas as pd

from common import (RAW_DIR, CLEAN_DIR, DB_PATH, SQL_PATH, clear_screen, heading, check)

# KEY = spelling found in raw data (lower case), VALUE = correct city name
CITY_NAMES = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}
YES_NO = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def audit(name, table):
    heading(f"AUDIT: {name}")
    print("Shape (rows, columns):", table.shape)
    report = pd.DataFrame({
        "data_type": table.dtypes.astype(str),
        "missing_count": table.isna().sum(),
        "missing_percent": (table.isna().mean() * 100).round(2),
    })
    print(report.to_string())


def clean_subscribers(raw):
    table = raw.drop_duplicates().copy()                              # Rule 1: remove exact duplicates
    table["city"] = table["city"].str.strip().str.lower().map(CITY_NAMES)    # Rule 2: 7 city names
    table["auto_renew"] = table["auto_renew"].str.strip().str.lower().map(YES_NO)    # Rule 3: Yes / No
    table.loc[(table["age"] < 10) | (table["age"] > 100), "age"] = float("nan")      # Rule 4: bad age -> missing
    return table.reset_index(drop=True)      # keep the original row order


def clean_recharges(raw, subscribers):
    table = raw.drop_duplicates().copy()                              # Rule 1: remove exact duplicates
    table = table[table["subscriber_id"].isin(subscribers["subscriber_id"])]    # Rule 2: known IDs only
    table["status"] = table["status"].str.strip().str.lower()         # Rule 3: lower case status

    # Rule 4: amount like "INR 499" is text -> rebuild from the subscriber's monthly recharge
    amount = pd.to_numeric(table["amount_inr"], errors="coerce")
    print("Text amounts rebuilt:", int(amount.isna().sum()))
    monthly = table["subscriber_id"].map(subscribers.set_index("subscriber_id")["monthly_recharge_inr"])
    table["amount_inr"] = amount.fillna(monthly).astype(int)

    # Rule 5: parse dates (SQLite keeps them as YYYY-MM-DD text)
    table["recharge_date"] = pd.to_datetime(table["recharge_date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    return table.reset_index(drop=True)


def read_queries():
    # Each query in the .sql file starts with a line like:  -- name: q1
    queries = {}
    name = None
    for line in SQL_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("-- name:"):
            name = line.split(":")[1].strip()
            queries[name] = ""
        elif name is not None:
            queries[name] += line + "\n"
    return queries


def main():
    clear_screen()
    if not (RAW_DIR / "subscribers.csv").exists():
        print("Raw data not found. First run:  python generate_data.py")
        raise SystemExit(1)

    raw_subs = pd.read_csv(RAW_DIR / "subscribers.csv")
    raw_rech = pd.read_csv(RAW_DIR / "recharges.csv")
    plans = pd.read_csv(RAW_DIR / "plans.csv")

    audit("subscribers (raw)", raw_subs)
    audit("recharges (raw)", raw_rech)

    heading("AUDIT FIGURES")
    check("Subscriber rows", len(raw_subs), 2415)
    check("Subscriber exact duplicates", int(raw_subs.duplicated().sum()), 15)
    check("Distinct subscriber IDs", raw_subs["subscriber_id"].nunique(), 2400)
    check("Blank ages", int(raw_subs["age"].isna().sum()), 99)
    bad_age = (raw_subs["age"] < 10) | (raw_subs["age"] > 100)
    check("Ages outside 10 to 100", int(bad_age.sum()), 6)
    check("Blank payment modes", int(raw_subs["payment_mode"].isna().sum()), 116)
    check("City spellings", raw_subs["city"].nunique(), 22)
    check("Auto-renew spellings", raw_subs["auto_renew"].nunique(), 6)
    check("Blank next-cycle recharges", int(raw_subs["next_cycle_recharge_inr"].isna().sum()), 516)
    check("Recharge rows", len(raw_rech), 13055)
    check("Recharge exact duplicates", int(raw_rech.duplicated().sum()), 60)
    check("Distinct recharge IDs", raw_rech["recharge_id"].nunique(), 12995)
    check("Amounts that are not numbers", int(pd.to_numeric(raw_rech["amount_inr"], errors="coerce").isna().sum()), 366)
    check("Status spellings", raw_rech["status"].nunique(), 6)
    unknown = ~raw_rech["subscriber_id"].isin(raw_subs["subscriber_id"])
    check("Rows with unknown subscriber", int(unknown.sum()), 10)

    heading("CLEANING")
    subs = clean_subscribers(raw_subs)
    rech = clean_recharges(raw_rech, subs)
    check("Clean subscriber rows", len(subs), 2400)
    check("Clean recharge rows", len(rech), 12985)
    print("City counts:", subs["city"].value_counts().to_dict())
    print("Auto-renew counts:", subs["auto_renew"].value_counts().to_dict())
    check("Churned subscribers", int(subs["churned"].sum()), 514)
    print("Status counts:", rech["status"].value_counts().to_dict())
    check("Total successful amount (INR)", int(rech.loc[rech["status"] == "success", "amount_inr"].sum()), 6457573)

    subs.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)

    heading("SQLITE DATABASE")
    connection = sqlite3.connect(DB_PATH)
    subs.to_sql("subscribers", connection, if_exists="replace", index=False)
    rech.to_sql("recharges", connection, if_exists="replace", index=False)
    plans.to_sql("plans", connection, if_exists="replace", index=False)
    connection.commit()
    print("Saved 3 tables to data/tataplay.db")

    queries = read_queries()

    heading("Q1 REVENUE BY PLAN")
    q1 = pd.read_sql_query(queries["q1"], connection)
    print(q1.to_string(index=False))
    # Confirm one row (Premium) again using only pandas
    merged = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
    premium = merged[merged["plan_id"] == "P05"]
    print("Pandas check for Premium -> revenue:", int(premium["amount_inr"].sum()),
          "average:", round(premium["amount_inr"].mean(), 2),
          "subscribers:", premium["subscriber_id"].nunique())

    heading("Q2 NEVER RECHARGED")
    q2 = pd.read_sql_query(queries["q2"], connection)
    print(q2.head(10).to_string(index=False))
    check("Never recharged subscribers", len(q2), 76)
    check("Among them tenure 0", int((q2["tenure_months"] == 0).sum()), 68)

    heading("Q3 RANKING INSIDE EACH CITY")
    q3 = pd.read_sql_query(queries["q3"], connection)
    print(q3.groupby("city").head(3).to_string(index=False))
    print("Rank-1 counts per city:", q3[q3["rank_no"] == 1].groupby("city").size().to_dict())

    heading("Q4 RUNNING TOTAL FOR TP00010")
    q4 = pd.read_sql_query(queries["q4"], connection)
    print(q4.to_string(index=False))
    check("Q4 rows", len(q4), 5)
    check("Q4 final total", int(q4["running_total"].iloc[-1]), 2490)

    connection.close()
    print()
    print("PART A COMPLETED")


if __name__ == "__main__":      # run main() only when we run this file directly
    main()
