
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PART D - TASK 1: SPLIT AND BASELINE
# --------------------------------------------------

RANDOM_STATE = 42

# Read subscriber features in their existing file order
df = pd.read_csv("outputs/subscriber_features.csv")

# Fill missing ticket-count values before splitting
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

# Define target
y = df["churned"].astype(int)

# Split subscriber IDs and target using stratified sampling
train_ids, test_ids, y_train, y_test = train_test_split(
    df["subscriber_id"],
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# Lazy baseline: predict no churn for every test subscriber
lazy_predictions = np.zeros(len(y_test), dtype=int)

results = {
    "train_rows": int(len(train_ids)),
    "test_rows": int(len(test_ids)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": round(
        accuracy_score(y_test, lazy_predictions), 4
    ),
    "lazy_recall": round(
        recall_score(y_test, lazy_predictions, zero_division=0), 4
    )
}

# Save results
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

with open(output_dir / "split_and_baseline.json", "w") as file:
    json.dump(results, file, indent=4)

print("PART D - TASK 1 COMPLETED")
print(json.dumps(results, indent=4))

# --------------------------------------------------
# PART D - TASK 2: HUNT FOR LEAKAGE
# --------------------------------------------------

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

# Candidate features from the project specification
numeric_features = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

categorical_features = ["line", "contract"]
leak_features = ["retention_offer_declined", "cancellation_reason"]

# Create clean feature matrix
X = pd.get_dummies(
    df[numeric_features + categorical_features],
    columns=categorical_features,
    drop_first=True
).astype(float)

# Leakage scan: direction-free single-feature ROC AUC
scan_features = numeric_features + leak_features
leakage_rows = []

for feature in scan_features:
    if feature in numeric_features:
        values = df[feature].copy()

        if feature == "avg_resolution_hours":
            values = values.fillna(values.median())

    elif feature == "retention_offer_declined":
        values = df[feature].fillna(0).astype(int)
           

    else:
        values = df[feature].fillna("").astype(str).str.strip().ne("").astype(int)

    auc = roc_auc_score(y, values)
    direction_free_auc = max(auc, 1 - auc)

    leakage_rows.append({
        "feature": feature,
        "single_feature_auc": round(direction_free_auc, 6),
        "flagged": bool(direction_free_auc >= 0.90)
    })

leakage_scan = pd.DataFrame(leakage_rows)
leakage_scan.to_csv("outputs/leakage_scan.csv", index=False)

# Logistic regression comparison on the same train/test split
train_mask = df["subscriber_id"].isin(train_ids)
test_mask = df["subscriber_id"].isin(test_ids)

X_clean_train = X.loc[train_mask]
X_clean_test = X.loc[test_mask]

y_train_ordered = y.loc[train_mask]
y_test_ordered = y.loc[test_mask]

comparison_rows = []

for variant in ["clean", "with_leaks"]:

    if variant == "clean":
        X_train_variant = X_clean_train.copy()
        X_test_variant = X_clean_test.copy()

    else:
        leak_data = pd.DataFrame(index=df.index)

        leak_data["retention_offer_declined"] = (
                df["retention_offer_declined"].fillna(0).astype(int)

        )

        leak_data["cancellation_reason"] = (
            df["cancellation_reason"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
            .astype(int)
        )

        X_train_variant = pd.concat(
            [X_clean_train, leak_data.loc[train_mask]], axis=1
        )

        X_test_variant = pd.concat(
            [X_clean_test, leak_data.loc[test_mask]], axis=1
        )

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42)
    )

    pipeline.fit(X_train_variant, y_train_ordered)

    probabilities = pipeline.predict_proba(X_test_variant)[:, 1]
    test_auc = roc_auc_score(y_test_ordered, probabilities)

    coefficients = pipeline.named_steps["logisticregression"].coef_[0]
    absolute_coefficients = np.abs(coefficients)

    comparison_rows.append({
        "variant": variant,
        "test_auc": round(test_auc, 6),
        "largest_abs_coefficient": round(
            absolute_coefficients.max(), 6
        ),
        "median_abs_other_coefficients": round(
            np.median(
                np.delete(
                    absolute_coefficients,
                    np.argmax(absolute_coefficients)
                )
            ), 6
        )
    })

leakage_comparison = pd.DataFrame(comparison_rows)
leakage_comparison.to_csv(
    "outputs/leakage_model_comparison.csv", index=False
)

print("\nLEAKAGE SCAN")
print(leakage_scan.to_string(index=False))

print("\nLEAKAGE MODEL COMPARISON")
print(leakage_comparison.to_string(index=False))

print("\nTASK 2 OUTPUT FILES SAVED")

# --------------------------------------------------
# PART D - TASK 3: MODEL FAMILY COMPARISON
# --------------------------------------------------

import time

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Prepare clean features and training data
X_model = X.loc[train_mask].copy()
y_model = y.loc[train_mask].copy()

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define all 16 models
models = {
    "lr": LogisticRegression(max_iter=1000, random_state=42),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),
    "knn_k7_manhattan": KNeighborsClassifier(
        n_neighbors=7, p=1
    ),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy", random_state=42
    ),
    "dt_gini": DecisionTreeClassifier(
        criterion="gini", random_state=42
    ),
    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy", max_depth=4, random_state=42
    ),

    "rf_10": RandomForestClassifier(
        n_estimators=10, random_state=42
    ),
    "rf_20": RandomForestClassifier(
        n_estimators=20, random_state=42
    ),
    "rf_50": RandomForestClassifier(
        n_estimators=50, random_state=42
    ),
    "rf_100": RandomForestClassifier(
        n_estimators=100, random_state=42
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1, max_depth=3,
        n_estimators=100, random_state=42
    ),
    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5, max_depth=3,
        n_estimators=100, random_state=42
    )
}

# Evaluation metrics
scoring = {
    "f1": "f1",
    "auc": "roc_auc",
    "accuracy": "accuracy"
}

model_rows = []

for model_name, model in models.items():

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        clone(model)
    )

    start_time = time.perf_counter()

    scores = cross_validate(
        pipeline,
        X_model,
        y_model,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )

    elapsed_time = time.perf_counter() - start_time

    auc_mean = scores["test_auc"].mean()
    auc_std = scores["test_auc"].std(ddof=1)

    model_rows.append({
        "model": model_name,
        "cv_f1_mean": scores["test_f1"].mean(),
        "cv_f1_std": scores["test_f1"].std(ddof=1),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": scores["test_accuracy"].mean(),
        "train_accuracy_mean": scores["train_accuracy"].mean(),
        "fit_seconds_mean": scores["fit_time"].mean()
    })

    print(f"Completed: {model_name}")

# Save model comparison
model_comparison = pd.DataFrame(model_rows)

model_comparison.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("\nPART D - TASK 3 COMPLETED")
print(model_comparison.round(4).to_string(index=False))
print("\nSaved: outputs/model_comparison.csv")

# --------------------------------------------------
# PART D - TASK 4: HANDLE CLASS IMBALANCE
# --------------------------------------------------

from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Fit preprocessing only on training data
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_clean_train)
X_test_imputed = imputer.transform(X_clean_test)

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# Define three strategies
strategies = {
    "none": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "class_weight_balanced": LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )
}

imbalance_rows = []

# Evaluate original and class-weight strategies
for strategy_name, model in strategies.items():

    model.fit(X_train_scaled, y_train_ordered)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]

    imbalance_rows.append({
        "strategy": strategy_name,
        "accuracy": accuracy_score(y_test_ordered, predictions),
        "precision": precision_score(
            y_test_ordered, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test_ordered, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test_ordered, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test_ordered, probabilities
        )
    })

# Apply SMOTE only to scaled training data
smote = SMOTE(random_state=42)

X_smote, y_smote = smote.fit_resample(
    X_train_scaled,
    y_train_ordered
)

smote_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

smote_model.fit(X_smote, y_smote)

smote_predictions = smote_model.predict(X_test_scaled)
smote_probabilities = smote_model.predict_proba(X_test_scaled)[:, 1]

imbalance_rows.append({
    "strategy": "smote",
    "accuracy": accuracy_score(
        y_test_ordered, smote_predictions
    ),
    "precision": precision_score(
        y_test_ordered, smote_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test_ordered, smote_predictions, zero_division=0
    ),
    "f1": f1_score(
        y_test_ordered, smote_predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(
        y_test_ordered, smote_probabilities
    )
})

# Save comparison results
imbalance_comparison = pd.DataFrame(imbalance_rows)

imbalance_comparison.to_csv(
    "outputs/imbalance_comparison.csv",
    index=False
)

# Update split and baseline JSON with SMOTE counts
with open("outputs/split_and_baseline.json", "r") as file:
    split_results = json.load(file)

split_results["smote_train_rows"] = int(len(y_smote))
split_results["smote_train_churners"] = int(y_smote.sum())

with open("outputs/split_and_baseline.json", "w") as file:
    json.dump(split_results, file, indent=4)

print("\nPART D - TASK 4 COMPLETED")
print(imbalance_comparison.round(4).to_string(index=False))

print("\nSMOTE TRAINING COUNTS")
print("SMOTE train rows:", len(y_smote))
print("SMOTE train churners:", int(y_smote.sum()))

print("\nSaved: outputs/imbalance_comparison.csv")

# --------------------------------------------------
# PART D - TASK 5: CHOOSE THRESHOLD BY MONEY
# --------------------------------------------------

from sklearn.metrics import confusion_matrix

# Train plain Logistic Regression on original training data
threshold_model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

threshold_model.fit(X_clean_train, y_train_ordered)

# Get churn probabilities for test subscribers
test_probabilities = threshold_model.predict_proba(
    X_clean_test
)[:, 1]

threshold_values = np.round(
    np.arange(0.10, 0.701, 0.05), 2
)

CONTACT_COST = 500
RETAINED_VALUE = 4800
RETENTION_RATE = 0.35

threshold_rows = []

for threshold in threshold_values:

    predictions = (test_probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test_ordered,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test_ordered, predictions, zero_division=0
    )

    recall = recall_score(
        y_test_ordered, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test_ordered, predictions, zero_division=0
    )

    net_value = (
        tp * RETENTION_RATE * RETAINED_VALUE
        - (tp + fp) * CONTACT_COST
    )

    threshold_rows.append({
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": round(net_value, 2)
    })

# Create and save threshold table
threshold_table = pd.DataFrame(threshold_rows)

threshold_table.to_csv(
    "outputs/threshold_table.csv",
    index=False
)

# Select maximum net-value threshold
best_value_index = threshold_table["net_value_inr"].idxmax()
best_value_row = threshold_table.loc[best_value_index]

# Select maximum F1 threshold; ties choose lower threshold
best_f1_index = threshold_table["f1"].idxmax()
best_f1_row = threshold_table.loc[best_f1_index]

chosen_threshold = {
    "threshold": float(best_value_row["threshold"]),
    "net_value_inr": float(best_value_row["net_value_inr"]),
    "f1_optimal_threshold": float(best_f1_row["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        best_f1_row["net_value_inr"]
    )
}

with open("outputs/chosen_threshold.json", "w") as file:
    json.dump(chosen_threshold, file, indent=4)

print("\nPART D - TASK 5 COMPLETED")
print(threshold_table.round(4).to_string(index=False))

print("\nCHOSEN THRESHOLD")
print(json.dumps(chosen_threshold, indent=4))

print("\nSaved: outputs/threshold_table.csv")
print("Saved: outputs/chosen_threshold.json")
# ============================================================
# PART D - TASK 6: MODEL AND SCORE EVERYONE
# ============================================================

from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
import json

# ------------------------------------------------------------
# 1. Save Logistic Regression coefficients
# ------------------------------------------------------------

coefficient_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

coefficient_pipeline.fit(X_clean_train, y_train_ordered)

coefficients = pd.DataFrame({
    "feature": X_clean_train.columns,
    "coefficient": coefficient_pipeline.named_steps[
        "logisticregression"
    ].coef_[0]
})

coefficients.to_csv("outputs/lr_coefficients.csv", index=False)

print("LOGISTIC REGRESSION COEFFICIENTS")
print(coefficients.to_string(index=False))


# ------------------------------------------------------------
# 2. Generate out-of-fold churn probabilities for all rows
# ------------------------------------------------------------

oof_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

oof_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = cross_val_predict(
    oof_pipeline,
    X,
    y,
    cv=oof_cv,
    method="predict_proba"
)[:, 1]

oof_roc_auc = roc_auc_score(y, oof_probabilities)


# ------------------------------------------------------------
# 3. Read the selected outreach threshold
# ------------------------------------------------------------

with open("outputs/chosen_threshold.json", "r") as file:
    threshold_info = json.load(file)

T = float(threshold_info["threshold"])


# ------------------------------------------------------------
# 4. Assign High, Medium and Low risk bands
# ------------------------------------------------------------

risk_bands = np.where(
    oof_probabilities >= T,
    "High",
    np.where(oof_probabilities >= T / 2, "Medium", "Low")
)


# ------------------------------------------------------------
# 5. Create and save churn scores for all subscribers
# ------------------------------------------------------------

scores_df = pd.DataFrame({
    "subscriber_id": df["subscriber_id"].values,
    "churn_probability": np.round(oof_probabilities, 4),
    "risk_band": risk_bands
})

scores_df.to_csv("outputs/churn_scores.csv", index=False)


# ------------------------------------------------------------
# 6. Create and save the scoring summary
# ------------------------------------------------------------

rows_per_band = (
    scores_df["risk_band"]
    .value_counts()
    .reindex(["High", "Medium", "Low"], fill_value=0)
    .to_dict()
)

churn_rates = (
    scores_df.assign(churned=y.values)
    .groupby("risk_band")["churned"]
    .mean()
    .reindex(["High", "Medium", "Low"])
    .fillna(0)
    .to_dict()
)

summary = {
    "oof_roc_auc": float(oof_roc_auc),
    "threshold": float(T),
    "rows_per_band": {
        band: int(count)
        for band, count in rows_per_band.items()
    },
    "churn_rate_per_band": {
        band: float(rate)
        for band, rate in churn_rates.items()
    }
}

with open("outputs/churn_scores_summary.json", "w") as file:
    json.dump(summary, file, indent=4)


# ------------------------------------------------------------
# 7. Display final results
# ------------------------------------------------------------

print("\nOUT-OF-FOLD ROC AUC:", round(oof_roc_auc, 4))
print("SELECTED THRESHOLD:", T)

print("\nRISK BAND COUNTS")
print(scores_df["risk_band"].value_counts())

print("\nCHURN RATE PER RISK BAND")
print(scores_df.assign(churned=y.values)
      .groupby("risk_band")["churned"].mean())

print("\nOUTPUT FILES SAVED:")
print("outputs/lr_coefficients.csv")
print("outputs/churn_scores.csv")
print("outputs/churn_scores_summary.json")

print("\nTOTAL SCORED SUBSCRIBERS:", len(scores_df))