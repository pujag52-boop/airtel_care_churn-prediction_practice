
import pandas as pd
from pathlib import Path

# Project paths
DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")

# Schema definition
SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


def is_missing(value):
    return str(value).strip().lower() in ["", "na", "null", "none"]


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record):
    violations = []

    for field, rules in SCHEMA.items():
        value = record.get(field, "")

        # Required value check
        if rules["required"] and is_missing(value):
            violations.append((field, "required"))
            continue

        # Type validation
        if rules["type"] == "int":
            converted_value = safe_int(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        elif rules["type"] == "float":
            converted_value = safe_float(value)

            if converted_value is None:
                violations.append((field, "type"))
                continue

        else:
            converted_value = str(value)

        # Minimum value check
        if "min" in rules and converted_value < rules["min"]:
            violations.append((field, "min"))

        # Maximum value check
        if "max" in rules and converted_value > rules["max"]:
            violations.append((field, "max"))

        # Allowed values check
        if "allowed" in rules and converted_value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def validate_file(file_path, stage):
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)

    validation_results = []
    rows_with_any_violation = 0

    for _, row in df.iterrows():
        record_violations = validate_record(row.to_dict())

        if record_violations:
            rows_with_any_violation += 1

        for field, rule in record_violations:
            validation_results.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": 1
            })

    return validation_results, rows_with_any_violation, len(df)


def run_validation():
    raw_file = DATA_DIR / "raw_subscribers.csv"
    clean_file = CLEAN_DIR / "subscribers.csv"

    all_results = []

    # Validate raw data
    raw_results, raw_violations, raw_rows = validate_file(
        raw_file, "raw"
    )
    all_results.extend(raw_results)

    all_results.append({
        "stage": "raw",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": raw_violations
    })

    all_results.append({
        "stage": "raw",
        "field": "ALL",
        "rule": "rows",
        "violations": raw_rows
    })

    # Validate clean data
    clean_results, clean_violations, clean_rows = validate_file(
        clean_file, "clean"
    )
    all_results.extend(clean_results)

    all_results.append({
        "stage": "clean",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": clean_violations
    })

    all_results.append({
        "stage": "clean",
        "field": "ALL",
        "rule": "rows",
        "violations": clean_rows
    })

    # Save validation report
    OUTPUT_DIR.mkdir(exist_ok=True)

    report = pd.DataFrame(
        all_results,
        columns=["stage", "field", "rule", "violations"]
    )

    report.to_csv(
        OUTPUT_DIR / "validation_report.csv",
        index=False
    )

    print("SCHEMA VALIDATION COMPLETED")
    print(report.to_string(index=False))


if __name__ == "__main__":
    run_validation()
