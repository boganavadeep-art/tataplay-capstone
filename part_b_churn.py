# PART B - CHURN PREDICTION (who will cancel in April 2026?)
# Target column: churned (1 = leaves, 0 = stays)
# Order of sets: TRAIN (learn) -> VALIDATION (choose) -> TEST (final check, only once)

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import (CLEAN_DIR, OUTPUT_DIR, NUMBER_COLUMNS, CATEGORY_COLUMNS, FEATURE_COLUMNS,
                    LEAKAGE_COLUMNS, add_recharge_features, clear_screen, heading, check)

MISSED_CHURNER_COST = 1200    # INR : we missed a subscriber who left
WASTED_OFFER_COST = 300       # INR : offer given to someone who would have stayed


def make_preprocessor(number_columns, category_columns):
    # Numbers    : fill missing with median, then scale
    # Categories : fill missing with most frequent value, then one-hot encode
    numbers = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categories = Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                           ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numbers, number_columns), ("cat", categories, category_columns)])


def make_model(algorithm):
    return Pipeline([("prep", make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)), ("model", algorithm)])


def business_cost(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    missed = int(((actual == 1) & (predicted == 0)).sum())
    wasted = int(((actual == 0) & (predicted == 1)).sum())
    return MISSED_CHURNER_COST * missed + WASTED_OFFER_COST * wasted


def best_threshold(model, x_val, y_val):
    probability = model.predict_proba(x_val)[:, 1]
    results = []
    for step in range(17):                          # 0.10, 0.15, ... 0.90
        threshold = round(0.10 + 0.05 * step, 2)
        cost = business_cost(y_val, probability >= threshold)
        results.append((cost, threshold))
    for cost, threshold in results:
        print(f"  threshold {threshold:.2f} -> validation cost INR {cost:,}")
    return min(results)                             # (lowest cost, its threshold)


def main():
    clear_screen()
    if not (CLEAN_DIR / "subscribers.csv").exists():
        print("Clean data not found. First run:  python part_a_data.py")
        raise SystemExit(1)

    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    table = add_recharge_features(subscribers, recharges)

    heading("TASK 1 : PROBLEM")
    target = table["churned"]
    print("Churners:", int(target.sum()), "of", len(table), f"({target.mean() * 100:.2f}%)")
    check("Subscribers with missing recency", int(table["recency_days"].isna().sum()), 76)

    heading("TASK 2 : SPLIT")
    x_rest, x_test, y_rest, y_test = train_test_split(
        table, target, test_size=0.20, stratify=target, random_state=42)
    x_train, x_val, y_train, y_val = train_test_split(
        x_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
    print("Rows     (train / validation / test):", len(x_train), len(x_val), len(x_test))
    print("Churners (train / validation / test):", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))

    heading("TASK 2b : LEAKAGE EXPERIMENT (validation rows)")
    print("Leakage columns:", LEAKAGE_COLUMNS)
    # closure_request_logged is Yes/No text and next_cycle_recharge_inr is a number
    for with_leak in [True, False]:
        numbers = NUMBER_COLUMNS + (["next_cycle_recharge_inr"] if with_leak else [])
        categories = CATEGORY_COLUMNS + (["closure_request_logged"] if with_leak else [])
        forest = Pipeline([("prep", make_preprocessor(numbers, categories)),
                           ("model", RandomForestClassifier(random_state=42))])
        forest.fit(x_train, y_train)
        predicted = forest.predict(x_val)
        label = "WITH leakage   " if with_leak else "WITHOUT leakage"
        print(f"{label}: accuracy {accuracy_score(y_val, predicted):.3f}, F1 {f1_score(y_val, predicted):.3f}")

    # From here we use only the safe feature columns
    x_train, x_val, x_test = x_train[FEATURE_COLUMNS], x_val[FEATURE_COLUMNS], x_test[FEATURE_COLUMNS]

    heading("TASK 3 : PREPROCESSING (fitted on train rows only)")
    preprocessor = make_preprocessor(NUMBER_COLUMNS, CATEGORY_COLUMNS)
    output = preprocessor.fit_transform(x_train)
    check("Output columns", output.shape[1], 31)
    medians = preprocessor.named_transformers_["num"].named_steps["fill"].statistics_
    check("Median age", float(medians[NUMBER_COLUMNS.index("age")]), 38.0)

    heading("TASK 4 : BASELINES (validation rows)")
    baselines = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Unrestricted Tree": DecisionTreeClassifier(random_state=42),
        "Default Forest": RandomForestClassifier(random_state=42),
    }
    for name, algorithm in baselines.items():
        model = make_model(algorithm).fit(x_train, y_train)
        predicted = model.predict(x_val)
        print(f"{name:20s}: accuracy {accuracy_score(y_val, predicted):.3f}, F1 {f1_score(y_val, predicted):.3f}")

    print("\nDepth | train accuracy | validation F1")
    for depth in range(1, 11):
        tree = make_model(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(x_train, y_train)
        print(f"{depth:5d} | {accuracy_score(y_train, tree.predict(x_train)):14.3f} |"
              f" {f1_score(y_val, tree.predict(x_val)):.3f}")

    heading("TASK 5 : GRID SEARCH (train rows only)")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    searches = {
        "Logistic Regression": (LogisticRegression(max_iter=1000),
                                {"model__C": [0.01, 0.1, 1, 10, 100]}),
        "Random Forest": (RandomForestClassifier(random_state=42),
                          {"model__max_depth": [4, 6, 8],
                           "model__max_features": [1, 2, 3, 4, 5],
                           "model__n_estimators": [100, 200, 300]}),
    }
    tuned = {}
    for name, (algorithm, grid) in searches.items():
        print(f"Searching {name} ... please wait")
        search = GridSearchCV(make_model(algorithm), grid, scoring="f1", cv=folds)
        search.fit(x_train, y_train)
        spread = search.cv_results_["std_test_score"][search.best_index_]
        print("Best settings:", search.best_params_)
        print(f"CV F1 mean {search.best_score_:.3f}, std {spread:.3f}, "
              f"fits {len(search.cv_results_['params']) * 5}")
        tuned[name] = search.best_estimator_

    heading("TASK 6 : THRESHOLD BY COST (validation rows)")
    choices = {}
    for name, model in tuned.items():
        print(name)
        cost, threshold = best_threshold(model, x_val, y_val)
        print(f"  Cheapest: threshold {threshold:.2f}, cost INR {cost:,}")
        choices[name] = (cost, threshold)

    selected = min(choices, key=lambda name: choices[name][0])    # decided BEFORE touching test rows
    print("\nSELECTED MODEL (lowest validation cost):", selected)

    heading("TASK 6b : TEST SET (used only once)")
    for name, model in tuned.items():
        threshold = choices[name][1]
        predicted = (model.predict_proba(x_test)[:, 1] >= threshold).astype(int)
        print(f"{name:20s}: threshold {threshold:.2f}, recall {recall_score(y_test, predicted):.3f}, "
              f"F1 {f1_score(y_test, predicted):.3f}, cost INR {business_cost(y_test, predicted):,}")
    print(f"No action cost      : INR {business_cost(y_test, np.zeros(len(y_test))):,}")
    print(f"Offer everybody cost: INR {business_cost(y_test, np.ones(len(y_test))):,}")

    final_model = tuned[selected]
    final_threshold = choices[selected][1]
    test_probability = final_model.predict_proba(x_test)[:, 1]
    test_predicted = (test_probability >= final_threshold).astype(int)
    print("Pass cost <= 74,160 :", business_cost(y_test, test_predicted) <= 74160)
    print("Pass recall >= 0.55 :", recall_score(y_test, test_predicted) >= 0.55)
    print("Pass F1 >= 0.50     :", f1_score(y_test, test_predicted) >= 0.50)

    heading("TASK 7 : EXPLAIN")
    names = [n.split("__")[1] for n in preprocessor.get_feature_names_out()]
    importance = pd.Series(tuned["Random Forest"].named_steps["model"].feature_importances_, index=names)
    print("Top 5 features of the forest:")
    print(importance.sort_values(ascending=False).head(5).round(3).to_string())
    weights = pd.Series(tuned["Logistic Regression"].named_steps["model"].coef_[0], index=names)
    print("\nLogistic Regression coefficients (+ means more churn, - means less churn):")
    chosen = ["support_calls_90d", "tenure_months", "n_failed_6m", "hours_watched_per_week",
              "recency_days", "auto_renew_No"]
    print(weights[chosen].round(3).to_string())

    heading("TASK 7 : SAVE, RELOAD, SCORE")
    model_path = OUTPUT_DIR / "churn_model.joblib"
    joblib.dump(final_model, model_path)
    reloaded = joblib.load(model_path)
    same = np.array_equal(reloaded.predict_proba(x_test), final_model.predict_proba(x_test))
    check("Reloaded model gives identical predictions", bool(same), True)

    scores = pd.DataFrame({
        "subscriber_id": table.loc[x_test.index, "subscriber_id"],
        "churned": y_test,
        "churn_probability": test_probability,
        "predicted_churn": test_predicted,
    })
    scores.to_csv(OUTPUT_DIR / "test_scores.csv", index=False)
    check("test_scores.csv rows", len(scores), 480)
    print()
    print("PART B COMPLETED")


if __name__ == "__main__":
    main()
