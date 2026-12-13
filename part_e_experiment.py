import json
from pathlib import Path

import pandas as pd

import part_e_extract
from contract import clean_for_prompt


# File paths
DATA_PATH = Path("data/clean/tickets.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load and select first 300 tickets in ticket_id order
df = pd.read_csv(DATA_PATH)

df = (
    df.sort_values("ticket_id")
    .head(300)
    .copy()
)

df["text"] = df["text"].fillna("").astype(str)


# Measure prompt cleaning
chars_before = sum(len(text) for text in df["text"])
chars_after = sum(
    len(clean_for_prompt(text))
    for text in df["text"]
)

reduction_pct = (
    (chars_before - chars_after) / chars_before * 100
    if chars_before else 0
)

prompt_cleaning = {
    "chars_before": chars_before,
    "chars_after": chars_after,
    "reduction_pct": round(reduction_pct, 2)
}

with open(OUTPUT_DIR / "prompt_cleaning.json", "w") as f:
    json.dump(prompt_cleaning, f, indent=2)


# Record every prompt sent to the mock model
original_mock_extract = part_e_extract.mock_extract

prompt_lengths = []


def recording_mock_extract(prompt, ticket_id, attempt):
    prompt_lengths.append(len(prompt))
    return original_mock_extract(prompt, ticket_id, attempt)


part_e_extract.mock_extract = recording_mock_extract


# Run experiments with 1, 2 and 3 attempts
tradeoff_rows = []
results_by_attempts = {}

for max_attempts in [1, 2, 3]:

    prompt_lengths.clear()
    results = []

    for _, row in df.iterrows():
        result = part_e_extract.extract(
            ticket_id=row["ticket_id"],
            text=clean_for_prompt(row["text"]),
            max_attempts=max_attempts
        )

        results.append(result)

    accepted = sum(
        result["status"] == "accepted"
        for result in results
    )

    rejected = len(results) - accepted

    total_calls = sum(
        result["attempts"]
        for result in results
    )

    tradeoff_rows.append({
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": round(total_calls / len(results), 4),
        "prompt_chars": sum(prompt_lengths)
    })

    results_by_attempts[max_attempts] = results


# Save extraction trade-off
tradeoff_df = pd.DataFrame(tradeoff_rows)

tradeoff_df.to_csv(
    OUTPUT_DIR / "extraction_tradeoff.csv",
    index=False
)


# Save detailed results for max_attempts = 2
two_attempt_results = results_by_attempts[2]

detail_rows = []

for result in two_attempt_results:

    extracted = result["result"] or {}

    detail_rows.append({
        "ticket_id": result["ticket_id"],
        "status": result["status"],
        "attempts": result["attempts"],
        "failure_reason": result["failure_reason"],
        "issue_type": extracted.get("issue_type", ""),
        "urgency": extracted.get("urgency", "")
    })

detail_df = pd.DataFrame(detail_rows)

detail_df.to_csv(
    OUTPUT_DIR / "extraction_results.csv",
    index=False
)


# Calculate issue type agreement for accepted extractions
def expected_issue_type(category):
    category = str(category).strip().lower()

    if category == "billing":
        return "billing"

    if any(word in category for word in ["router", "roaming", "sim"]):
        return "technical"

    if "cancellation" in category:
        return "cancellation"

    return "other"


accepted_results = [
    result
    for result in two_attempt_results
    if result["status"] == "accepted"
]

ticket_categories = df.set_index("ticket_id")["category"]

agreements = []

for result in accepted_results:

    ticket_id = result["ticket_id"]

    expected = expected_issue_type(
        ticket_categories.loc[ticket_id]
    )

    actual = result["result"]["issue_type"]

    agreements.append(actual == expected)

issue_type_agreement = (
    sum(agreements) / len(agreements)
    if agreements else 0
)

quality = {
    "accepted": len(accepted_results),
    "issue_type_agreement": round(issue_type_agreement, 4)
}

with open(OUTPUT_DIR / "extraction_quality.json", "w") as f:
    json.dump(quality, f, indent=2)


# Restore original mock function
part_e_extract.mock_extract = original_mock_extract


# Display results
print("EXTRACTION EXPERIMENT COMPLETED")

print("\nTRADE-OFF RESULTS:")
print(tradeoff_df.to_string(index=False))

print("\nPROMPT CLEANING:")
print(json.dumps(prompt_cleaning, indent=2))

print("\nEXTRACTION QUALITY:")
print(json.dumps(quality, indent=2))

print("\nOUTPUT FILE CHECK:")

for filename in [
    "extraction_tradeoff.csv",
    "extraction_results.csv",
    "prompt_cleaning.json",
    "extraction_quality.json"
]:
    print(filename, ":", (OUTPUT_DIR / filename).exists())