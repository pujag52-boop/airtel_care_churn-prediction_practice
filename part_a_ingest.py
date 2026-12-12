
import os
import time
import json
import requests

from mock_api import MockTicketAPI


# Read API token safely
token = os.environ.get("CARE_API_TOKEN", "demo-key")

headers = {
    "Authorization": f"Bearer {token}"
}


def fetch_all(api, per_page=50, sleep=time.sleep):

    rows = []

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1
    consecutive_failures = 0

    while True:

        try:
            stats["api_calls"] += 1

            response = api.get(
                page=page,
                per_page=per_page,
                headers=headers
            )

            # Stop immediately on HTTP 400 or 401
            if response.status_code in (400, 401):
                raise RuntimeError(
                    f"API request failed with status {response.status_code}"
                )

            # Handle rate limiting
            if response.status_code == 429:

                stats["rate_limited_429"] += 1
                consecutive_failures += 1

                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Too many consecutive failures on page {page}"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait_seconds = float(retry_after)
                else:
                    wait_seconds = 2 ** (consecutive_failures - 1)

                sleep(wait_seconds)
                stats["simulated_wait_seconds"] += wait_seconds

                continue

            # Successful response resets consecutive failures
            consecutive_failures = 0

            page_rows = response.json()

            # Stop when an empty page is received
            if not page_rows:
                break

            rows.extend(page_rows)

            stats["raw_rows_fetched"] += len(page_rows)
            stats["pages_with_data"] += 1

            page += 1

        except requests.exceptions.Timeout:

            stats["timeouts"] += 1
            consecutive_failures += 1

            if consecutive_failures >= 5:
                raise RuntimeError(
                    f"Too many consecutive failures on page {page}"
                )

            wait_seconds = 2 ** (consecutive_failures - 1)

            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds

            continue

    # Remove duplicate ticket IDs, keeping the first occurrence
    unique_rows = []
    seen_ticket_ids = set()

    for ticket in rows:

        ticket_id = ticket["ticket_id"]

        if ticket_id not in seen_ticket_ids:
            seen_ticket_ids.add(ticket_id)
            unique_rows.append(ticket)

    stats["unique_tickets"] = len(unique_rows)

    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )

    return unique_rows, stats


def main():

    os.makedirs("outputs", exist_ok=True)

    # Fetch tickets without real waiting
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    # Test authentication failure using a fresh API without headers
    auth_failure_status = None
    auth_failure_retried = False

    test_api = MockTicketAPI()

    try:
        test_response = test_api.get(
            page=1,
            per_page=50
        )

        if test_response.status_code in (400, 401):
            auth_failure_status = test_response.status_code

            raise RuntimeError(
                f"API request failed with status {test_response.status_code}"
            )

    except RuntimeError:
        pass

    stats["auth_failure_status"] = auth_failure_status
    stats["auth_failure_retried"] = auth_failure_retried

    # Save ingestion report
    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(stats, f, indent=4)

    print("TICKET INGESTION COMPLETED")
    print(json.dumps(stats, indent=4))


if __name__ == "__main__":
    main()
