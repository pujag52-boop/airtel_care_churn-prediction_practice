
import hashlib
import json
import random
import re
from pathlib import Path

import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

RAW_SUBSCRIBERS = DATA_DIR / "raw_subscribers.csv"
PLANS_FILE = DATA_DIR / "plans.csv"
RAW_USAGE = DATA_DIR / "monthly_usage.csv"

CLEAN_SUBSCRIBERS = CLEAN_DIR / "subscribers.csv"
CLEAN_TICKETS = CLEAN_DIR / "tickets.csv"
CLEAN_USAGE = CLEAN_DIR / "monthly_usage.csv"


# --------------------------------------------------
# 2. AUDIT RAW SUBSCRIBERS
# --------------------------------------------------

def create_audit_report():

    df = pd.read_csv(
        RAW_SUBSCRIBERS,
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        PLANS_FILE,
        dtype=str,
        keep_default_na=False
    )

    def is_missing(series):
        return (
            series.astype(str)
            .str.strip()
            .str.lower()
            .isin(["", "na", "null", "none"])
        )

    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    total_billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    valid_billing = (
        tenure.between(1, 72)
        & (charges > 0)
        & total_billed.notna()
    )

    billing_mismatch = (
        total_billed[valid_billing]
        != tenure[valid_billing] * charges[valid_billing]
    )

    valid_plan_ids = set(plans["plan_id"].astype(str).str.strip())
    plan_values = df["plan_id"].astype(str).str.strip()

    unknown_plan_id = (
        (plan_values != "")
        & (~plan_values.isin(valid_plan_ids))
    )

    without_exact_duplicates = df.drop_duplicates()

    audit_results = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(df.duplicated().sum())),
        (
            "key_duplicate_rows_after_exact",
            int(without_exact_duplicates.duplicated(
                subset=["subscriber_id"]
            ).sum())
        ),
        ("missing_tenure_months", int(is_missing(df["tenure_months"]).sum())),
        (
            "missing_monthly_charges_inr",
            int(is_missing(df["monthly_charges_inr"]).sum())
        ),
        (
            "missing_support_calls_30d",
            int(is_missing(df["support_calls_30d"]).sum())
        ),
        ("missing_plan_id", int(is_missing(df["plan_id"]).sum())),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        (
            "tenure_out_of_range",
            int((tenure.notna() & ~tenure.between(1, 72)).sum())
        ),
        (
            "monthly_charges_not_positive",
            int((charges.notna() & (charges <= 0)).sum())
        ),
        ("billing_total_mismatch", int(billing_mismatch.sum())),
        (
            "unparseable_signup_date",
            int(pd.to_datetime(
                df["signup_date"], errors="coerce"
            ).isna().sum())
        ),
        ("unknown_plan_id", int(unknown_plan_id.sum()))
    ]

    report = pd.DataFrame(
        audit_results,
        columns=["check", "value"]
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    report.to_csv(OUTPUT_DIR / "audit_report.csv", index=False)

    print("\nRAW SUBSCRIBER AUDIT COMPLETED")
    print(report.to_string(index=False))


# --------------------------------------------------
# 3. READ AND STANDARDISE RAW SUBSCRIBERS
# --------------------------------------------------

def read_subscribers():

    df = pd.read_csv(
        RAW_SUBSCRIBERS,
        dtype=str,
        keep_default_na=False
    )

    # Rule 1: Trim every column and collapse inner spaces.
    for column in df.columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # Rule 2: Convert placeholders to missing values.
    # Empty cancellation_reason is legitimate.
    for column in df.columns:
        if column == "cancellation_reason":
            continue

        df[column] = df[column].replace(
            r"(?i)^(?:|na|null|none)$",
            pd.NA,
            regex=True
        )

    return df


# --------------------------------------------------
# 4. CLEAN SUBSCRIBER DATA
# --------------------------------------------------

def clean_subscribers():

    df = read_subscribers()
    original_row_count = len(df)

    # Rule 3: Standardise text fields.
    df["name"] = df["name"].str.title()

    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
    )

    df["contract"] = df["contract"].replace(
        {"mnth-to-month": "month-to-month"}
    )

    df["city"] = df["city"].str.title()

    # Rule 4: Remove exact duplicates.
    df = df.drop_duplicates().copy()

    exact_duplicates_dropped = original_row_count - len(df)

    # Keep latest last_updated.
    # On a tie, keep the row appearing later in the file.
    df["_file_order"] = range(len(df))

    df["_last_updated_sort"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    before_key_dedup = len(df)

    df = df.sort_values(
        ["_last_updated_sort", "_file_order"],
        kind="mergesort"
    )

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    ).copy()

    stale_key_duplicates_dropped = before_key_dedup - len(df)

    # Rule 5: Reject missing or unknown plan IDs.
    plans = pd.read_csv(
        PLANS_FILE,
        dtype=str,
        keep_default_na=False
    )

    valid_plan_ids = set(plans["plan_id"].astype(str).str.strip())

    missing_plan = df["plan_id"].isna()

    unknown_plan = (
        df["plan_id"].notna()
        & ~df["plan_id"].isin(valid_plan_ids)
    )

    rejected_subscribers = []

    for _, row in df[missing_plan].iterrows():
        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })

    for _, row in df[unknown_plan].iterrows():
        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    rejected_subscriber_count = len(rejected_subscribers)

    df = df[~(missing_plan | unknown_plan)].copy()

    # Rule 6: Convert numeric columns.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Invalid tenure and non-positive charges become missing.
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = float("nan")

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = float("nan")

    # Rule 7: Imputation flags.
    for column in [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d"
    ]:
        df[column + "_imputed"] = df[column].isna()

    imputed_tenure = int(df["tenure_months_imputed"].sum())
    imputed_charges = int(df["monthly_charges_inr_imputed"].sum())
    imputed_support = int(df["support_calls_30d_imputed"].sum())

    # Impute tenure using overall median.
    df["tenure_months"] = df["tenure_months"].fillna(
        df["tenure_months"].median()
    )

    # Impute support calls using overall median.
    df["support_calls_30d"] = df["support_calls_30d"].fillna(
        df["support_calls_30d"].median()
    )

    # Impute monthly charges using median within the same plan.
    plan_medians = df.groupby("plan_id")[
        "monthly_charges_inr"
    ].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # Rule 8: Parse signup dates.
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df["signup_date"] = df["signup_date"].fillna("")

    signup_date_invalid_flagged = int(
        df["signup_date_invalid"].sum()
    )

    # Rule 9: Billing mismatch.
    billing_calculated = (
        df["tenure_months"] * df["monthly_charges_inr"]
    )

    billing_mismatch = (
        df["total_billed_inr"].notna()
        & (df["total_billed_inr"] != billing_calculated)
        & ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
    )

    df["billing_mismatch"] = billing_mismatch

    billing_mismatch_flagged = int(
        df["billing_mismatch"].sum()
    )

    # Rule 10: Final columns and order.
    final_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df.sort_values(
        "subscriber_id",
        kind="mergesort"
    ).reset_index(drop=True)

    df = df[final_columns].copy()

    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for column in integer_columns:
        df[column] = df[column].astype(int)

    df.to_csv(CLEAN_SUBSCRIBERS, index=False)

    counts = {
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": rejected_subscriber_count,
        "imputed_tenure_months": imputed_tenure,
        "imputed_monthly_charges_inr": imputed_charges,
        "imputed_support_calls_30d": imputed_support,
        "billing_mismatch_flagged": billing_mismatch_flagged,
        "signup_date_invalid_flagged": signup_date_invalid_flagged,
        "subscribers_out": len(df)
    }

    return df, rejected_subscribers, counts


# --------------------------------------------------
# 5. CLEAN TICKETS
# --------------------------------------------------

def clean_tickets(clean_subscriber_ids, tickets):

    ticket_df = pd.DataFrame(tickets)

    rejected = []

    orphan_mask = ~ticket_df["subscriber_id"].isin(
        clean_subscriber_ids
    )

    orphan_tickets = ticket_df[orphan_mask]

    for _, row in orphan_tickets.iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    ticket_df = ticket_df[~orphan_mask].copy()

    ticket_df["created_at"] = pd.to_datetime(
        ticket_df["created_at"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    ticket_df["created_at"] = ticket_df["created_at"].fillna("")

    ticket_df["resolution_hours"] = ticket_df[
        "resolution_hours"
    ].apply(
        lambda value: (
            "" if pd.isna(value) or value is None else value
        )
    )

    ticket_df = ticket_df.sort_values(
        "ticket_id"
    ).reset_index(drop=True)

    ticket_df.to_csv(CLEAN_TICKETS, index=False)

    return len(ticket_df), rejected


# --------------------------------------------------
# 6. CLEAN MONTHLY USAGE
# --------------------------------------------------

def clean_usage(clean_subscriber_ids):

    usage = pd.read_csv(
        RAW_USAGE,
        dtype=str,
        keep_default_na=False
    )

    orphan_mask = ~usage["subscriber_id"].isin(
        clean_subscriber_ids
    )

    orphan_usage = usage[orphan_mask]

    rejected = []

    for _, row in orphan_usage.iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                str(row["subscriber_id"]) + "|" + str(row["month"])
            ),
            "reason": "orphan_subscriber"
        })

    usage = usage[~orphan_mask].copy()

    usage = usage.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    usage.to_csv(CLEAN_USAGE, index=False)

    return len(usage), rejected


# --------------------------------------------------
# 7. IMPUTATION EXPERIMENT
# --------------------------------------------------

def run_imputation_experiment():

    raw = pd.read_csv(
        RAW_SUBSCRIBERS,
        dtype=str,
        keep_default_na=False
    )

    raw["monthly_charges_inr"] = pd.to_numeric(
        raw["monthly_charges_inr"],
        errors="coerce"
    )

    # Identify original valid charges.
    raw_valid = (
        raw["monthly_charges_inr"].notna()
        & (raw["monthly_charges_inr"] > 0)
    )

    raw_valid_ids = set(
        raw.loc[raw_valid, "subscriber_id"]
    )

    cleaned = pd.read_csv(
        CLEAN_SUBSCRIBERS,
        dtype=str,
        keep_default_na=False
    )

    cleaned["monthly_charges_inr"] = pd.to_numeric(
        cleaned["monthly_charges_inr"]
    )

    # Only subscribers with valid original charges.
    experiment = cleaned[
        cleaned["subscriber_id"].isin(raw_valid_ids)
    ].sort_values("subscriber_id").reset_index(drop=True)

    rng = random.Random(7)

    selected_indices = rng.sample(
        range(len(experiment)),
        200
    )

    selected = experiment.iloc[selected_indices].copy()
    remaining = experiment.drop(selected_indices).copy()

    actual_values = selected["monthly_charges_inr"]

    global_mean = remaining["monthly_charges_inr"].mean()
    global_median = remaining["monthly_charges_inr"].median()

    plan_medians = remaining.groupby("plan_id")[
        "monthly_charges_inr"
    ].median()

    plan_predictions = selected["plan_id"].map(plan_medians)

    plan_predictions = plan_predictions.fillna(global_median)

    results = [
        {
            "strategy": "global_mean",
            "mae_inr": round(
                (actual_values - global_mean).abs().mean(), 2
            )
        },
        {
            "strategy": "global_median",
            "mae_inr": round(
                (actual_values - global_median).abs().mean(), 2
            )
        },
        {
            "strategy": "plan_median",
            "mae_inr": round(
                (actual_values - plan_predictions).abs().mean(), 2
            )
        }
    ]

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "imputation_experiment.csv",
        index=False
    )


# --------------------------------------------------
# 8. COMPLETE CLEANING RUN
# --------------------------------------------------

def run_cleaning():

    CLEAN_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Recreate the audit report.
    create_audit_report()

    # Fetch tickets once using the existing ingestion function.
    api = MockTicketAPI()

    tickets, ticket_stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    # First full subscriber cleaning run.
    clean_df, rejected_subscribers, counts = clean_subscribers()

    # Hash after first run.
    hash_run1 = hashlib.sha256(
        CLEAN_SUBSCRIBERS.read_bytes()
    ).hexdigest()

    # Second independent subscriber cleaning run.
    clean_df_second, _, _ = clean_subscribers()

    # Hash after second run.
    hash_run2 = hashlib.sha256(
        CLEAN_SUBSCRIBERS.read_bytes()
    ).hexdigest()

    clean_ids = set(clean_df["subscriber_id"])

    # Clean tickets and monthly usage.
    tickets_out, rejected_tickets = clean_tickets(
        clean_ids,
        tickets
    )

    usage_out, rejected_usage = clean_usage(clean_ids)

    # Combine all rejected rows.
    rejected_rows = (
        rejected_subscribers
        + rejected_tickets
        + rejected_usage
    )

    pd.DataFrame(
        rejected_rows,
        columns=["entity", "record_id", "reason"]
    ).to_csv(
        OUTPUT_DIR / "rejected_rows.csv",
        index=False
    )

    # Imputation experiment.
    run_imputation_experiment()

    # Complete clean log.
    counts.update({
        "tickets_out": tickets_out,
        "usage_rows_out": usage_out,
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": hash_run1,
        "sha256_run2": hash_run2
    })

    with open(
        OUTPUT_DIR / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(counts, file, indent=4)

    print("\nCLEANING COMPLETED")
    print(json.dumps(counts, indent=4))

    print("\nIMPUTATION EXPERIMENT")
    print(
        pd.read_csv(
            OUTPUT_DIR / "imputation_experiment.csv"
        ).to_string(index=False)
    )

    print("\nSHA-256 MATCH:", hash_run1 == hash_run2)


if __name__ == "__main__":
    run_cleaning()
