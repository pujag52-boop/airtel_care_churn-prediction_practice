
from pathlib import Path
import json

import pandas as pd


# 1. Load input files
extractions = pd.read_csv("outputs/extraction_results.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
churn_scores = pd.read_csv("outputs/churn_scores.csv")
features = pd.read_csv("outputs/subscriber_features.csv")


# 2. Keep accepted extractions only
accepted = extractions[
    extractions["status"] == "accepted"
].copy()


# 3. Attach ticket dates and subscriber IDs
merged = accepted.merge(
    tickets[["ticket_id", "subscriber_id", "created_at"]],
    on="ticket_id",
    how="inner",
    validate="one_to_one"
)


# 4. Attach churn-risk scores
merged = merged.merge(
    churn_scores[
        ["subscriber_id", "churn_probability", "risk_band"]
    ],
    on="subscriber_id",
    how="left",
    validate="many_to_one"
)


# 5. Attach actual churn labels from feature table
merged = merged.merge(
    features[["subscriber_id", "churned"]],
    on="subscriber_id",
    how="left",
    validate="many_to_one"
)

if len(merged) != len(accepted):
    raise ValueError("Some accepted tickets were lost during joining.")

if merged[["risk_band", "churn_probability", "churned"]].isna().any().any():
    raise ValueError("Missing churn-risk or actual churn information.")


# 6. Define sorting order
urgency_order = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}

risk_order = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}

merged["urgency_rank"] = merged["urgency"].map(urgency_order)
merged["risk_rank"] = merged["risk_band"].map(risk_order)

if merged[["urgency_rank", "risk_rank"]].isna().any().any():
    raise ValueError("Unexpected urgency or risk band found.")


# 7. Build urgency-only queue
urgency_queue = merged.sort_values(
    ["urgency_rank", "created_at", "ticket_id"],
    ascending=True,
    kind="stable"
).head(25).copy()


# 8. Build risk-aware queue
risk_aware_queue = merged.sort_values(
    ["urgency_rank", "risk_rank", "created_at", "ticket_id"],
    ascending=True,
    kind="stable"
).head(25).copy()


# 9. Calculate actual churn rate for distinct subscribers
def distinct_subscriber_churn_rate(queue):
    subscribers = queue[
        ["subscriber_id", "churned"]
    ].drop_duplicates(subset="subscriber_id")

    return float(subscribers["churned"].mean())


base_churn_rate = float(features["churned"].mean())

urgency_distinct = urgency_queue["subscriber_id"].nunique()
risk_distinct = risk_aware_queue["subscriber_id"].nunique()

urgency_churn_rate = distinct_subscriber_churn_rate(urgency_queue)
risk_aware_churn_rate = distinct_subscriber_churn_rate(risk_aware_queue)

risk_aware_lift = (
    risk_aware_churn_rate / base_churn_rate
    if base_churn_rate > 0 else 0
)

urgency_low_band_tickets = int(
    (urgency_queue["risk_band"] == "Low").sum()
)


# 10. Save risk-aware priority queue
output_columns = [
    "ticket_id",
    "subscriber_id",
    "urgency",
    "issue_type",
    "risk_band",
    "churn_probability"
]

priority_queue = risk_aware_queue[output_columns].copy()

Path("outputs").mkdir(exist_ok=True)

priority_queue.to_csv(
    "outputs/priority_queue.csv",
    index=False
)


# 11. Save evaluation metrics
evaluation = {
    "base_churn_rate": round(base_churn_rate, 4),
    "urgency_only_distinct_subscribers": int(urgency_distinct),
    "urgency_only_churn_rate": round(urgency_churn_rate, 4),
    "risk_aware_distinct_subscribers": int(risk_distinct),
    "risk_aware_churn_rate": round(risk_aware_churn_rate, 4),
    "risk_aware_lift": round(risk_aware_lift, 2),
    "urgency_only_low_band_tickets": urgency_low_band_tickets
}

with open("outputs/queue_evaluation.json", "w") as file:
    json.dump(evaluation, file, indent=4)


# 12. Display results
print("PART E PRIORITY QUEUE COMPLETED")

print("\nAccepted extractions:", len(accepted))
print("Joined records:", len(merged))

print("\nQUEUE EVALUATION:")
print(json.dumps(evaluation, indent=4))

print("\nFIRST 5 RISK-AWARE QUEUE TICKETS:")
print(priority_queue.head().to_string(index=False))

print("\nOUTPUT FILES:")
print("outputs/priority_queue.csv")
print("outputs/queue_evaluation.json")
