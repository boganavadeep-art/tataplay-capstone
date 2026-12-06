# PART C - SEGMENTS, SPEND MODEL AND REVENUE AT RISK

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import CLEAN_DIR, OUTPUT_DIR, clear_screen, heading, check

CLUSTER_COLUMNS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_COLUMNS = ["tenure_months", "monthly_recharge_inr", "hours_watched_per_week",
                 "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
CHOSEN_K = 4
RIDGE_ALPHA = 10.0
LASSO_ALPHA = 1.0


def name_segments(profile):
    # Premium = highest mean recharge, At-Risk = highest churn rate
    names = {}
    premium = profile["mean_recharge"].idxmax()
    at_risk = profile["churn_rate"].idxmax()
    names[premium] = "Premium"
    names[at_risk] = "At-Risk" if at_risk != premium else "Premium At-Risk"
    others = [s for s in profile.index if s not in names]
    others.sort(key=lambda s: profile.loc[s, "mean_tenure"], reverse=True)
    for segment, name in zip(others, ["Loyal Regulars", "Light Users"]):
        names[segment] = name
    return names


def main():
    clear_screen()
    if not (OUTPUT_DIR / "test_scores.csv").exists():
        print("test_scores.csv not found. First run:  python part_b_churn.py")
        raise SystemExit(1)

    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")

    heading("TASK 1 : K-MEANS")
    scaler = StandardScaler()
    scaled = scaler.fit_transform(subscribers[CLUSTER_COLUMNS])
    print(" K | inertia | silhouette")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
        print(f"{k:2d} | {km.inertia_:7.1f} | {silhouette_score(scaled, km.labels_):.3f}")
    print("Chosen K =", CHOSEN_K)

    heading("TASK 2 : PROFILE AND NAME")
    kmeans = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
    subscribers["segment"] = kmeans.fit_predict(scaled)
    profile = subscribers.groupby("segment").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"))
    names = name_segments(profile)
    profile.insert(0, "name", [names[s] for s in profile.index])
    print(profile.round(3).to_string())

    heading("TASK 2 : ASSIGN A NEW SUBSCRIBER BY HAND")
    new = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_COLUMNS)
    # Step 1: scale  (value - mean) / standard deviation
    new_scaled = (new.values[0] - scaler.mean_) / scaler.scale_
    print("Scaled values:", np.round(new_scaled, 3))
    # Step 2: distance to every centre, smallest wins
    distances = []
    for number, centre in enumerate(kmeans.cluster_centers_):
        distance = float(np.sqrt(((new_scaled - centre) ** 2).sum()))
        distances.append(distance)
        print(f"Distance to segment {number} ({names[number]}): {distance:.3f}")
    by_hand = int(np.argmin(distances))
    by_predict = int(kmeans.predict(scaler.transform(new))[0])
    print("By hand:", by_hand, "| predict():", by_predict, "|", names[by_hand])
    check("Hand answer agrees with predict", by_hand == by_predict, True)

    subscribers["segment_name"] = subscribers["segment"].map(names)
    subscribers[["subscriber_id", "segment", "segment_name"] + CLUSTER_COLUMNS].to_csv(
        OUTPUT_DIR / "segments.csv", index=False)
    check("segments.csv rows", len(subscribers), 2400)

    heading("TASK 3 : CORRELATION")
    columns = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    correlation = subscribers[columns].corr()
    print(correlation.round(3).to_string())
    print("\nPairs above 0.9:")
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            if correlation.iloc[i, j] > 0.9:
                print(f"{columns[i]} and {columns[j]}: {correlation.iloc[i, j]:.3f}")

    heading("TASK 3 : SPEND MODELS")
    # Only subscribers who stayed have a next-cycle recharge value
    known = subscribers.dropna(subset=["next_cycle_recharge_inr"])
    x_train, x_test, y_train, y_test = train_test_split(
        known[SPEND_COLUMNS], known["next_cycle_recharge_inr"], test_size=0.20, random_state=42)
    check("Train rows", len(x_train), 1508)
    check("Test rows", len(x_test), 378)
    spend_scaler = StandardScaler()
    train_scaled = spend_scaler.fit_transform(x_train)
    test_scaled = spend_scaler.transform(x_test)

    models = {
        "Linear": LinearRegression(),
        f"Ridge (alpha={RIDGE_ALPHA})": Ridge(alpha=RIDGE_ALPHA),
        f"Lasso (alpha={LASSO_ALPHA})": Lasso(alpha=LASSO_ALPHA),
    }
    coefficients = {}
    for name, model in models.items():
        model.fit(train_scaled, y_train)
        print(f"{name:20s}: test R2 {r2_score(y_test, model.predict(test_scaled)):.4f}")
        coefficients[name] = model.coef_
    coefficient_table = pd.DataFrame(coefficients, index=SPEND_COLUMNS)
    print(coefficient_table.round(2).to_string())
    lasso_column = f"Lasso (alpha={LASSO_ALPHA})"
    print("Lasso made zero:", list(coefficient_table.index[coefficient_table[lasso_column] == 0]))

    heading("TASK 3b : STABILITY (five 80% subsamples)")
    position = SPEND_COLUMNS.index("hours_watched_per_week")
    linear_values, ridge_values = [], []
    sample_size = int(0.8 * len(x_train))
    for seed in range(5):
        rows = np.random.RandomState(seed).choice(len(x_train), sample_size, replace=False)
        sample = StandardScaler().fit_transform(x_train.iloc[rows])
        target = y_train.iloc[rows]
        linear_values.append(LinearRegression().fit(sample, target).coef_[position])
        ridge_values.append(Ridge(alpha=RIDGE_ALPHA).fit(sample, target).coef_[position])
    print("Linear coefficients:", np.round(linear_values, 2))
    print("Ridge coefficients :", np.round(ridge_values, 2))
    print(f"Population std -> Linear {np.std(linear_values):.2f}, Ridge {np.std(ridge_values):.2f}")

    heading("TASK 4 : REVENUE AT RISK")
    scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")
    ridge = models[f"Ridge (alpha={RIDGE_ALPHA})"]
    priority = scores.merge(subscribers[["subscriber_id", "segment_name"] + SPEND_COLUMNS], on="subscriber_id")
    priority["predicted_next_recharge_inr"] = ridge.predict(spend_scaler.transform(priority[SPEND_COLUMNS]))
    priority["revenue_at_risk_inr"] = priority["churn_probability"] * priority["predicted_next_recharge_inr"]
    top = priority.sort_values(["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True]).head(15)
    top = top[["subscriber_id", "segment_name", "churn_probability",
               "predicted_next_recharge_inr", "revenue_at_risk_inr", "churned"]]
    top.to_csv(OUTPUT_DIR / "retention_priority.csv", index=False)
    print(top.round(3).to_string(index=False))
    check("Priority rows", len(top), 15)
    print("Churned among top 15:", int(top["churned"].sum()), "(needs at least 9)")
    print("Note: these are test subscribers whose real outcome is already known.")
    print()
    print("PART C COMPLETED")


if __name__ == "__main__":
    main()
