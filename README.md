# Tata Play Subscriber Retention and Support Copilot

## Overview

One internal tool in four connected Parts. All data is synthetic and all money is in INR.

| Part | What it does | Script(s) |
|---|---|---|
| A | Audit, clean and store the data in SQLite | `part_a_data.py`, `sql/queries.sql` |
| B | Predict which subscribers leave in April 2026 | `part_b_churn.py` |
| C | Segments, spend model, revenue at risk | `part_c_segments.py` |
| D | Support copilot (offline mock language model) | `llm_client.py`, `part_d1` to `part_d5` |

`common.py` holds the paths, feature lists and the recharge-feature function used by Parts B and D.

## Reproduce

Use Python 3.11 or 3.12. Commands are for Windows (VS Code, Command Prompt terminal).
The first install is large, and the first run of step 11 downloads the embedding model, so internet is needed for those.

1. `python -m venv .venv`
2. `.venv\Scripts\activate`
3. `python -m pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a_data.py`
6. `python part_b_churn.py`
7. `python part_c_segments.py`
8. `python part_d1_client.py`
9. `python part_d2_classify.py`
10. `python part_d3_extract.py`
11. `python part_d4_policy.py`
12. `python part_d5_briefs.py`
13. `python update_readme.py`
14. `python check_project.py`

The last line of step 4 must be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

## Part A

### Audit of raw subscribers (2,415 rows, 17 columns)

| Column | Type | Missing | Missing % |
|---|---|---|---|
| subscriber_id, city, plan_id | text | 0 | 0 |
| tenure_months | integer | 0 | 0 |
| age | float | 99 | 4.10 |
| payment_mode | text | 116 | 4.80 |
| auto_renew | text | 0 | 0 |
| add_on_count, monthly_recharge_inr | integer | 0 | 0 |
| hours_watched_per_week, hd_hours_per_week, sports_hours_per_week | float | 0 | 0 |
| channels_watched, support_calls_90d | integer | 0 | 0 |
| closure_request_logged | text | 0 | 0 |
| next_cycle_recharge_inr | float | 516 | 21.37 |
| churned | integer | 0 | 0 |

### Audit of raw recharges (13,055 rows, 6 columns)

recharge_id, subscriber_id, recharge_date, amount_inr, status and channel are all read as text, each with 0 missing (0%).

Other findings: 15 duplicate subscriber rows, 2,400 distinct IDs, 6 ages outside 10 to 100, 22 city spellings,
6 auto-renew spellings, 60 duplicate recharge rows, 12,995 distinct recharge IDs, 366 non-numeric amounts,
6 status spellings, 10 rows with an unknown subscriber.

### Cleaning rules (no missing value is filled)

Subscribers: remove exact duplicates; map city spellings to 7 names; map auto-renew to Yes/No; ages outside 10 to 100 become missing.

Recharges: remove exact duplicates; remove unknown subscribers; lower-case status; rebuild the 364 text amounts from the
subscriber's monthly recharge (these are wrong-format values, not blanks); parse dates.

### Results

- Subscribers 2,400. Recharges 12,985.
- Cities: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
- Auto-renew: No 1,355, Yes 1,045. Churned 514 (21.42%).
- Status: success 11,442, failed 1,422, pending 121. Successful amount INR 6,457,573.

### SQL results

Q1 revenue by plan:

| Plan | Revenue INR | Average INR | Subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

The Premium row was confirmed with pandas.

Q2: 76 subscribers never had a successful recharge, 68 of them with tenure 0. An INNER JOIN keeps only subscribers
that have a matching recharge row, so exactly these people would disappear. LEFT JOIN with `IS NULL` keeps them.

Q3: rank-1 counts are Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4.
RANK leaves gaps after ties, DENSE_RANK does not, ROW_NUMBER gives every row its own number (ties broken by ID).

Q4: TP00010 has 5 successful recharges and the running total ends at INR 2,490.

## Part B

The numbers below come from a run with Python 3.13 and scikit-learn 1.9.1. Other versions may differ slightly in the forest.

### Task 1: framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to give a subscriber a retention offer before April 2026 |
| Who acts and what do they do? | The retention desk contacts risky subscribers with an offer |
| Exact target column | `churned` |
| Number, category or absent? | Category (1 = leaves, 0 = stays) |
| Cost of a wrong prediction | Missed churner INR 1,200; needless offer INR 300 |

Class balance: 514 of 2,400 (21.42%).

### Task 2: features, split, leakage

Added `n_success_6m`, `n_failed_6m`, `recency_days` as of 2026-03-31. Recency is missing for 76 subscribers.
Split (stratified, random_state 42): train 1,440 / validation 480 / test 480, with 308 / 103 / 103 churners.

Leakage columns: `closure_request_logged` and `next_cycle_recharge_inr`. Neither is known when we predict.

| Random forest on validation | Accuracy | F1 |
|---|---|---|
| With leakage columns | 0.983 | 0.961 |
| Without | 0.823 | 0.514 |

### Task 3: preprocessing

One ColumnTransformer: numbers get median fill then scaling, categories get most-frequent fill then one-hot.
Output 31 columns, median age 38.0.

Order of sets: preprocessing and models are fitted on train; settings use cross-validation inside train; thresholds and the
model are chosen on validation; test is used only at the end. No test row was used for imputing, scaling, encoding or thresholds.

### Task 4: baselines (validation)

| Model | Accuracy | F1 |
|---|---|---|
| Majority class | 0.785 | 0.000 |
| Logistic Regression | 0.833 | 0.560 |
| Unrestricted tree | 0.750 | 0.459 |
| Default forest | 0.823 | 0.514 |

| Tree depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Training accuracy keeps rising while validation F1 falls after depth 6. That is overfitting.

### Task 5: grid search (5-fold StratifiedKFold, shuffle, random_state 42, scoring F1)

| Model | Best settings | CV F1 mean | std | Fits |
|---|---|---|---|---|
| Logistic Regression | C=100 | 0.507 | 0.035 | 25 |
| Random Forest | depth 8, max_features 5, 100 trees | 0.439 | 0.061 | 225 |

Forest grid: max_depth 4, 6, 8; max_features 1 to 5; n_estimators 100, 200, 300.
Logistic Regression is more consistent across folds (smaller std), so its score depends less on which rows were picked.
The PDF reference for the forest is 0.434 (std 0.060); ours differs slightly and is reported as measured.

### Task 6: threshold by cost, then test once

Thresholds 0.10 to 0.90 in steps of 0.05 on validation.
Cheapest: Random Forest 0.30 (INR 53,100); Logistic Regression 0.20 (INR 56,400).

| Test set | Recall | F1 | Cost INR |
|---|---|---|---|
| Random Forest (selected) | 0.718 | 0.607 | 54,900 |
| Logistic Regression | 0.835 | 0.591 | 51,000 |

No action costs INR 123,600. Offering everybody costs INR 113,100.

The Random Forest was selected because it had the lowest validation cost (INR 53,100 against INR 56,400).
The choice was fixed before looking at the test set. It passes all three bars: cost at most INR 74,160, recall at least 0.55
and F1 at least 0.50. Logistic Regression happened to be cheaper on test, but switching now would mean choosing on test data.

### Task 7: explain, save, score

Top 5 forest features: support_calls_90d 0.196, recency_days 0.091, tenure_months 0.082, n_success_6m 0.079,
hd_hours_per_week 0.067.

| Logistic coefficient | Sign | Business reading |
|---|---|---|
| support_calls_90d (+1.075) | + | More support calls, more likely to leave |
| tenure_months (-0.511) | - | Older subscribers are more loyal |
| n_failed_6m (+0.211) | + | Failed recharges push people away |
| auto_renew_No (+0.289) | + | Without auto-renew the risk is higher |

`outputs/churn_model.joblib` reloads with identical predictions. `outputs/test_scores.csv` has 480 rows.

## Part C

### Task 1: K-means on tenure, weekly hours, monthly recharge (StandardScaler, random_state 42, n_init 10)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| Silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

Chosen K = 4. Inertia still falls strongly from 3 to 4, the silhouettes for 3, 4 and 5 are almost equal, and four groups
are easy to explain to the retention desk.

### Task 2: segments

| Segment | Size | Mean tenure | Mean hours | Mean recharge INR | Churn rate |
|---|---|---|---|---|---|
| Light Users | 593 | 23.6 | 7.1 | 301 | 22.4% |
| Loyal Regulars | 543 | 34.2 | 22.2 | 560 | 13.4% |
| Premium (highest recharge) | 480 | 34.2 | 33.6 | 942 | 10.6% |
| At-Risk (highest churn) | 784 | 6.3 | 14.9 | 514 | 32.8% |

New subscriber (4 months, 15 hours, INR 520): scaled values -1.206, -0.323, -0.143. Distances: Light Users 1.708,
Loyal Regulars 2.094, Premium 3.117, At-Risk 0.153. Nearest is At-Risk, and `predict` agrees.

### Task 3: collinearity and spend models

Pairs above 0.9: hours/HD 0.979, hours/sports 0.947, hours/channels 0.938, HD/sports 0.927, HD/channels 0.921.

1,508 train and 378 test rows. Features: tenure, monthly recharge, hours, HD hours, sports hours, channels.

| Model | Test R2 |
|---|---|
| Linear | 0.9930 |
| Ridge (alpha 10) | 0.9932 |
| Lasso (alpha 1) | 0.9931 |

Lasso made tenure, hours and channels zero. Total hours carries almost the same information as HD and sports hours,
so once those two are in the model it adds nothing new. Channels is redundant for the same reason, and tenure does not help
predict the amount.

Stability: five 80% subsamples (seeds 0 to 4). The spread is the population standard deviation of the
`hours_watched_per_week` coefficient: Linear 1.95, Ridge 1.35. The PDF reference for Ridge is about 0.90; the value depends on
alpha and on how rows are sampled, and ours is reported as measured. With correlated features a single coefficient moves a lot
(it even changes sign between Linear and Ridge), so do not trust one coefficient on its own.

### Task 4: revenue at risk

Revenue at risk = churn probability x predicted next recharge (Ridge). The top 15 are in
`outputs/retention_priority.csv`; 12 of them churned. The first five are TP00798 (INR 797), TP02346 (INR 737),
TP02228 (INR 694), TP00923 (INR 691) and TP00986 (INR 638).
This list uses test subscribers whose real outcome is already known, so it is a demonstration and not a live forecast.

## Part D

All model calls go through `mock_llm.py`. Setting `LLM_MODE=live` switches the client to a real endpoint, with the key read
from the `LLM_API_KEY` environment variable. No key is written in the code.

The result blocks below are filled from real runs by `python update_readme.py`.

### Task 1: reliable client

Retries happen only on 429 (at most 3, waiting 0.05 x 2^n seconds). 400, 401 and 404 raise an error at once.

<!-- D1 START -->
```text
Demo 1 (no header)      -> 401: missing or wrong Authorization header
Demo 2 (wrong URL)      -> 404: wrong URL
Demo 3 (max_tokens=3)   -> finish_reason: length | reply: I am
Demo 4 (memory test)    -> without history: I do not know your name.
                        -> with history   : Your name is Navadeep.
The model has no memory of its own. We must send old messages again.
Demo 5 (30 calls)       -> successful 30, rate limited 3, total calls 33
```
<!-- D1 END -->

### Task 2: prompts and classifier

Three prompts: weak, strong zero-shot (one role, the task, exactly four labels, reply with only the label) and few-shot
(strong prompt plus 13 examples).

<!-- D2 START -->
```text
Readable tickets: 146
weak      : valid labels 0 of 146, correct n/a, rate limits recovered 18
zero_shot : valid labels 146 of 146, correct 123 (84.25%), rate limits recovered 18
few_shot  : valid labels 146 of 146, correct 142 (97.26%), rate limits recovered 18

Tickets still wrong with few-shot:
T0041: true=plan_change, predicted=billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan.
T0094: true=cancellation, predicted=signal | I want to cancel my subscription because the picture keeps freezing.
T0110: true=signal, predicted=cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night.
T0136: true=signal, predicted=cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help.
```
<!-- D2 END -->

Fix for tickets with two intents: tell the model to pick the action the customer is asking for now and to ignore topics
mentioned only as background. Add two or three such mixed examples to the few-shot list and check again on unseen tickets.

Chain-of-thought is worth its extra cost when a ticket has several intents or negations and a wrong route is expensive.
For simple single-intent tickets it adds tokens and time with little gain.

### Task 3: validated extraction

`subscriber_id` is optional because many tickets do not mention it. A failed reply is retried up to 2 times with a
`VALIDATION ERROR:` message, then marked `manual_review`.

<!-- D3 START -->
```text
Input 1: VALID, urgency became 3
Input 2: FAILED, field=urgency, error type=less_than_equal
Input 3: FAILED, field=category, error type=literal_error

Tickets processed: 150
Valid first time: 118
Valid after one retry: 28
Valid after two retries: 0
manual_review: 4
First-attempt failures: 32
Rate limits recovered: 23
```
<!-- D3 END -->

### Task 4: policy assistant

Character chunks (400 with 60 overlap), in-memory ChromaDB with cosine distance, embedding model `all-MiniLM-L6-v2`.
Below the threshold the fixed fallback sentence is returned without calling the model. The threshold is the midpoint between
the lowest answerable and highest unanswerable top-1 similarity. It is chosen on the same 16 questions, so it is optimistic.

<!-- D4 START -->
```text
Embedding model: all-MiniLM-L6-v2
Chunks (size 400, overlap 60): 13
Correct file in top 3: 12 of 12
Fact present in top 3: 12 of 12
Answerable top-1 similarity: 0.334 to 0.637
Unanswerable top-1 similarity: 0.069, -0.047, 0.295, 0.304
Threshold: 0.319 (gap between groups 0.030)
Keyword baseline, correct file in top 3: 11 of 12
Grounded answers containing the fact: 12 of 12
Unanswerable questions given the fallback: 4 of 4

Grounded vs ungrounded for: Is international roaming available on the mobile app?
Grounded  : I don't have enough information to answer that.
Ungrounded: As of my last update, this is usually processed within 3 working days and the fee is typically INR 500.

Size | overlap | chunks | file in top 3 | fact in top 3
 400 |      60 |     13 |            12 | 12
 200 |      30 |     25 |            12 | 11
Conclusion: size 400 keeps the needed fact in the top 3 more often, so we keep 400.
```
<!-- D4 END -->

### Task 5: retention briefs

Risk band: High from 0.40, Medium from 0.20, otherwise Low. Offers: High with 3 or more failed recharges gets an auto-renew
setup call and 7-day grace extension; otherwise High with tenure 12 or more gets 15% off the next three recharges; other High
get a free add-on pack for 2 months; Medium and Low get no offer. Retrieval of the three chunks is filtered to the
retention offers policy, because the brief must follow that file.

<!-- D5 START -->
```text
subscriber | probability | band | tenure | failed | policy source
TP00798 | 0.818 | High | 13 | 3 | retention_offers_policy.txt
TP02346 | 0.727 | High | 52 | 4 | retention_offers_policy.txt
TP02228 | 0.583 | High | 22 | 1 | retention_offers_policy.txt
TP00923 | 0.532 | High | 46 | 1 | retention_offers_policy.txt
TP00986 | 0.705 | High | 0 | 0 | retention_offers_policy.txt
TP00453 | 0.576 | High | 6 | 1 | retention_offers_policy.txt
TP00061 | 0.689 | High | 0 | 0 | retention_offers_policy.txt
TP01620 | 0.653 | High | 5 | 1 | retention_offers_policy.txt
TP00188 | 0.657 | High | 38 | 3 | retention_offers_policy.txt
TP02317 | 0.443 | High | 34 | 2 | retention_offers_policy.txt
TP01548 | 0.366 | Medium | 34 | 2 | retention_offers_policy.txt
TP01015 | 0.402 | High | 16 | 2 | retention_offers_policy.txt
TP00834 | 0.651 | High | 10 | 2 | retention_offers_policy.txt
TP02113 | 0.745 | High | 50 | 3 | retention_offers_policy.txt
TP00447 | 0.443 | High | 1 | 0 | retention_offers_policy.txt

Briefs validated: 15 of 15; all consistency checks passed
```
<!-- D5 END -->

## Limitations and Next Steps

1. All data is synthetic, so results may not hold for real subscribers. Next: validate on real, permitted data.
2. Only one observation window and one churn month are used. Next: test on several later months.
3. The language model is a fixed keyword-based mock, so its accuracy says little about a real model. Next: evaluate a real model.
4. The top 15 list uses test subscribers whose outcome is already known. Next: score current, unlabelled subscribers.
5. The retrieval threshold is tuned on only 16 questions and the gap is thin. Next: build a larger separate question set.
6. The brief does not check whether an offer was accepted in the last 180 days, because that history is not in the data.
