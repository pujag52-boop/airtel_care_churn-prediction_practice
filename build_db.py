
import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def load_csv(path):
    return pd.read_csv(path)


def insert_test_subscriber(
    con,
    subscriber_id,
    name,
    phone,
    plan_id,
    include_support=True
):
    columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned"
    ]

    values = [
        subscriber_id,
        name,
        phone,
        "Delhi",
        plan_id,
        "month-to-month",
        12,
        599.0,
        0,
        None,
        None,
        0,
        0
    ]

    if include_support:
        columns.insert(8, "support_calls_30d")
        values.insert(8, 0)

    column_names = ", ".join(columns)
    placeholders = ", ".join(["?"] * len(values))

    con.execute(
        f"""
        INSERT INTO subscribers ({column_names})
        VALUES ({placeholders})
        """,
        values
    )


def run_constraint_tests(con):
    results = []

    existing_phone = con.execute(
        "SELECT phone FROM subscribers LIMIT 1"
    ).fetchone()[0]

    existing_agent = con.execute(
        "SELECT agent_id FROM agents LIMIT 1"
    ).fetchone()[0]

    def run_test(test_name, operation):
        con.execute("SAVEPOINT constraint_test")

        try:
            message = operation()
            raised = False

        except sqlite3.IntegrityError as error:
            message = str(error)
            raised = True

        finally:
            con.execute("ROLLBACK TO constraint_test")
            con.execute("RELEASE constraint_test")

        results.append({
            "test": test_name,
            "raised": raised,
            "message": message
        })

    # Test 1: Unknown plan ID must fail.
    def test_unknown_plan():
        insert_test_subscriber(
            con,
            "S_TEST_01",
            "Test User",
            "9999900001",
            "P99"
        )

    run_test("fk_unknown_plan", test_unknown_plan)

    # Test 2: Duplicate subscriber ID must fail.
    def test_duplicate_id():
        insert_test_subscriber(
            con,
            "S0001",
            "Test User",
            "9999900002",
            "P01"
        )

    run_test("pk_duplicate", test_duplicate_id)

    # Test 3: Duplicate phone number must fail.
    def test_duplicate_phone():
        insert_test_subscriber(
            con,
            "S_TEST_03",
            "Test User",
            existing_phone,
            "P01"
        )

    run_test("unique_phone", test_duplicate_phone)

    # Test 4: NULL name must fail.
    def test_null_name():
        insert_test_subscriber(
            con,
            "S_TEST_04",
            None,
            "9999900004",
            "P01"
        )

    run_test("not_null_name", test_null_name)

    # Test 5: Unknown subscriber in ticket must fail.
    def test_unknown_subscriber():
        con.execute(
            """
            INSERT INTO tickets (
                ticket_id,
                subscriber_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours,
                "text"
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "T_TEST_05",
                "S9999",
                "2026-01-01",
                "Billing",
                "Phone",
                "Low",
                "Delhi",
                existing_agent,
                1.0,
                "Constraint test"
            )
        )

    run_test("fk_unknown_subscriber", test_unknown_subscriber)

    # Test 6: Verify default values.
    def test_defaults():
        insert_test_subscriber(
            con,
            "S_TEST_06",
            "Default Test",
            "9999900006",
            "P01",
            include_support=False
        )

        row = con.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            ("S_TEST_06",)
        ).fetchone()

        return (
            f"country={row[0]};"
            f"support_calls_30d={row[1]}"
        )

    run_test("defaults", test_defaults)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "outputs/constraint_tests.csv",
        index=False
    )

    print("\nCONSTRAINT TEST RESULTS:")
    print(results_df.to_string(index=False))

    return results_df


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Rebuild database from the clean CSV files.
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = sqlite3.connect(DB_PATH)

    # Enable foreign key enforcement on this connection.
    con.execute("PRAGMA foreign_keys = ON")

    try:
        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            con.executescript(file.read())

        # 1. Load plans.
        plans = load_csv("data/plans.csv")

        plans = plans[
            [
                "plan_id",
                "plan_name",
                "line",
                "monthly_price_inr",
                "data_cap_gb"
            ]
        ]

        plans.to_sql(
            "plans",
            con,
            if_exists="append",
            index=False
        )

        # 2. Load subscribers.
        subscribers = load_csv(
            "data/clean/subscribers.csv"
        )

        subscriber_columns = [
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
            "churned"
        ]

        subscribers = subscribers[
            subscriber_columns
        ].copy()

        subscribers["autopay"] = (
            subscribers["autopay"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "yes": 1,
                "no": 0
            })
        )

        subscribers = subscribers.astype(object).where(
            pd.notna(subscribers),
            None
        )

        subscribers.to_sql(
            "subscribers",
            con,
            if_exists="append",
            index=False
        )

        # 3. Load agents.
        agents = load_csv("data/agents.csv")

        agents = agents[
            [
                "agent_id",
                "agent_name",
                "city",
                "hours_before",
                "hours_after"
            ]
        ]

        agents.to_sql(
            "agents",
            con,
            if_exists="append",
            index=False
        )

        # 4. Load tickets.
        tickets = load_csv(
            "data/clean/tickets.csv"
        )

        tickets = tickets[
            [
                "ticket_id",
                "subscriber_id",
                "created_at",
                "category",
                "channel",
                "priority",
                "city",
                "agent_id",
                "resolution_hours",
                "text"
            ]
        ].copy()

        tickets = tickets.astype(object).where(
            pd.notna(tickets),
            None
        )

        tickets.to_sql(
            "tickets",
            con,
            if_exists="append",
            index=False
        )

        # 5. Load monthly usage.
        usage = load_csv(
            "data/clean/monthly_usage.csv"
        )

        usage = usage[
            [
                "subscriber_id",
                "month",
                "data_gb"
            ]
        ]

        usage.to_sql(
            "monthly_usage",
            con,
            if_exists="append",
            index=False
        )

        con.commit()

        print("DATABASE LOAD COMPLETED")

        # Run database constraint tests.
        run_constraint_tests(con)

        # Verify row counts after all tests.
        table_names = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage"
        ]

        counts = []

        for table in table_names:
            row_count = con.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            counts.append({
                "table": table,
                "rows": row_count
            })

        counts_df = pd.DataFrame(counts)

        counts_df.to_csv(
            "outputs/db_counts.csv",
            index=False
        )

        print("\nFINAL DATABASE COUNTS:")
        print(counts_df.to_string(index=False))

        print("\nSaved: data/care.db")
        print("Saved: outputs/db_counts.csv")
        print("Saved: outputs/constraint_tests.csv")

    finally:
        con.close()


if __name__ == "__main__":
    main()
