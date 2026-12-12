
import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

DATA_DIR = Path("data")
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = Path("outputs")


# --------------------------------------------------
# 2. SCHEMA DEFINITION
# --------------------------------------------------

SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": [
            "P01", "P02", "P03", "P04",
            "P05", "P06", "P07", "P08"
        ]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": [
            "month-to-month",
            "one-year",
            "two-year"
        ]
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


# --------------------------------------------------
# 3. MISSING VALUE CHECK
# --------------------------------------------------

def is_missing(value):

    return str(value).strip().lower() in [
        "",
        "na",
        "null",
        "none"
    ]


# --------------------------------------------------
# 4. SAFE NUMERIC CONVERSION
# --------------------------------------------------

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


# --------------------------------------------------
# 5. VALIDATE ONE RECORD
# --------------------------------------------------

def validate_record(record, schema):

    violations = []

    for field, rules in schema.items():

        value = record.get(field, "")

        # Check required values.
        if rules["required"] and is_missing(value):

            violations.append((field, "required"))

            # Stop checking this field.
            continue

        # Check data type.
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

        # Check minimum value.
        if (
            "min" in rules
            and converted_value < rules["min"]
        ):

            violations.append((field, "min"))

        # Check maximum value.
        if (
            "max" in rules
            and converted_value > rules["max"]
        ):

            violations.append((field, "max"))

        # Check allowed values.
        if (
            "allowed" in rules
            and converted_value not in rules["allowed"]
        ):

            violations.append((field, "allowed"))

    return violations


# --------------------------------------------------
# 6. VALIDATE COMPLETE FILE
# --------------------------------------------------

def validate_file(file_path, stage):

    df = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False
    )

    validation_results = []

    rows_with_any_violation = 0

    for _, row in df.iterrows():

        record = row.to_dict()

        record_violations = validate_record(
            record,
            SCHEMA
        )

        if record_violations:

            rows_with_any_violation += 1

        for field, rule in record_violations:

            validation_results.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": 1
            })

    return (
        validation_results,
        rows_with_any_violation,
        len(df)
    )


# --------------------------------------------------
# 7. RUN RAW AND CLEAN VALIDATION
# --------------------------------------------------

def run_validation():

    raw_file = DATA_DIR / "raw_subscribers.csv"

    clean_file = CLEAN_DIR / "subscribers.csv"

    all_results = []

    # Validate raw subscribers.
    raw_results, raw_violations, raw_rows = validate_file(
        raw_file,
        "raw"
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

    # Validate cleaned subscribers.
    clean_results, clean_violations, clean_rows = validate_file(
        clean_file,
        "clean"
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

    # Create validation report.
    OUTPUT_DIR.mkdir(exist_ok=True)

    report = pd.DataFrame(
        all_results,
        columns=[
            "stage",
            "field",
            "rule",
            "violations"
        ]
    )

    report.to_csv(
        OUTPUT_DIR / "validation_report.csv",
        index=False
    )

    print("\nSCHEMA VALIDATION COMPLETED")

    print(report.to_string(index=False))


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    run_validation()
