import json

from contract import build_prompt, parse, check
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    last_failure = ""
    total_attempts = 0

    for attempt in range(1, max_attempts + 1):
        total_attempts += 1

        feedback = ""

        if last_failure:
            feedback = (
                "Your previous response was invalid: "
                + last_failure
                + ". Please return valid JSON matching the contract."
            )

        prompt = build_prompt(text, feedback)

        raw_response = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw_response)

        except ValueError:
            last_failure = "parse"
            continue

        problems = check(result)

        if problems:
            last_failure = "; ".join(problems)
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": total_attempts,
            "failure_reason": "",
            "result": result
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": total_attempts,
        "failure_reason": last_failure,
        "result": None
    }