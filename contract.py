
import json


# One contract definition used by both prompt generation and validation
CONTRACT = {
    "reasoning": {
        "type": "string"
    },
    "customer_name": {
        "type": "string_or_null"
    },
    "product": {
        "type": "string_or_null"
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": "number_or_null"
    }
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    contract_text = json.dumps(CONTRACT, indent=2)

    prompt = (
        "Extract the information from the customer message.\n"
        "Write only valid JSON following this contract:\n"
        f"{contract_text}\n"
    )

    if feedback:
        prompt += feedback.strip() + "\n"

    prompt += f"MESSAGE: {clean_for_prompt(text)}"

    return prompt


def parse(raw):
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("parse") from exc

    if not isinstance(result, dict):
        raise ValueError("parse")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"missing key: {key}")
            continue

        value = result[key]
        expected_type = rule["type"]

        if expected_type == "string":
            if not isinstance(value, str):
                problems.append(f"wrong type: {key} must be a string")

        elif expected_type == "string_or_null":
            if value is not None and not isinstance(value, str):
                problems.append(f"wrong type: {key} must be a string or null")

        elif expected_type == "boolean":
            if not isinstance(value, bool):
                problems.append(f"wrong type: {key} must be a boolean")

        elif expected_type == "number_or_null":
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                problems.append(f"wrong type: {key} must be a number or null")

        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(
                f"invalid value: {key} must be one of {rule['allowed']}"
            )

    return problems
