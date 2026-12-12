
import os
import re
import time
import sqlite3
import numpy as np
import pandas as pd
import duckdb


# SQL ROUND uses half-away-from-zero, while pandas
# uses round-to-even. Small differences up to 0.01
# are accepted during numeric comparison.

TOLERANCE = 0.01 + 1e-9

DB_PATH = "data/care.db"
QUERY_PATH = "queries.sql"


def read_query(query_name):
    with open(QUERY_PATH, encoding="utf-8") as file:
        text = file.read()

    parts = re.split(
        r"^-- name: (\w+)\s*$",
        text,
        flags=re.M
    )

    queries = dict(zip(parts[1::2], parts[2::2]))

    if query_name not in queries:
        raise ValueError(f"Query not found: {query_name}")

    return queries[query_name].strip()


def read_sql_output(query_name):
    return pd.read_csv(
        f"outputs/sql_{query_name}.csv"
    )


def compare_dataframes(sql_df, other_df, query_name, engine):
    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    match = True

    if list(sql_df.columns) != list(other_df.columns):
        match = False

    elif len(sql_df) != len(other_df):
        match = False

    else:
        for column in sql_df.columns:

            left = sql_df[column]
            right = other_df[column]

            left_numeric = pd.to_numeric(
                left, errors="coerce"
            )

            right_numeric = pd.to_numeric(
                right, errors="coerce"
            )

            numeric_column = (
                pd.api.types.is_numeric_dtype(left)
                or pd.api.types.is_numeric_dtype(right)
            )

            if numeric_column:

                if not left_numeric.isna().equals(
                    right_numeric.isna()
                ):
                    match = False
                    break

                valid = (
                    left_numeric.notna()
                    & right_numeric.notna()
                )

                if not np.allclose(
                    left_numeric[valid],
                    right_numeric[valid],
                    atol=TOLERANCE,
                    rtol=0
                ):
                    match = False
                    break

            else:
                left_text = left.fillna("").astype(str)
                right_text = right.fillna("").astype(str)

                if not left_text.equals(right_text):
                    match = False
                    break

    return {
        "query": query_name,
        "engine": engine,
        "rows_sql": len(sql_df),
        "rows_other": len(other_df),
        "match": match
    }


# --------------------------------------------------
# PANDAS QUERY 02: PLAN SUMMARY
# --------------------------------------------------

def pandas_q02(subscribers, plans):

    merged = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner"
    )

    result = (
        merged.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_count=("churned", "sum")
        )
        .reset_index()
    )

    result["churn_rate_pct"] = (
        100.0 * result["churn_count"]
        / result["subscribers"]
    )

    result["avg_charges_inr"] = (
        result["avg_charges_inr"].round(2)
    )

    result["churn_rate_pct"] = (
        result["churn_rate_pct"].round(2)
    )

    return result[
        [
            "plan_id",
            "subscribers",
            "avg_charges_inr",
            "churn_rate_pct"
        ]
    ].sort_values("plan_id").reset_index(drop=True)


# --------------------------------------------------
# PANDAS QUERY 03: PLAN LEFT JOIN
# --------------------------------------------------

def pandas_q03(subscribers, plans):

    result = plans[
        ["plan_id", "plan_name"]
    ].merge(
        subscribers.groupby("plan_id").size().rename(
            "subscribers"
        ),
        on="plan_id",
        how="left"
    )

    result["subscribers"] = (
        result["subscribers"].fillna(0).astype(int)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


# --------------------------------------------------
# PANDAS QUERY 05: SET OPERATIONS
# --------------------------------------------------

def pandas_q05(tickets):

    billing = set(
        tickets.loc[
            tickets["category"].str.lower() == "billing",
            "subscriber_id"
        ].dropna()
    )

    router = set(
        tickets.loc[
            tickets["category"].str.lower() == "router",
            "subscriber_id"
        ].dropna()
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])


# --------------------------------------------------
# PANDAS QUERY 06: SLOW BILLING SUBSCRIBERS
# --------------------------------------------------

def pandas_q06(tickets):

    closed_billing = tickets[
        (tickets["category"].str.lower() == "billing")
        & tickets["resolution_hours"].notna()
    ].copy()

    overall_avg = (
        closed_billing["resolution_hours"].mean()
    )

    result = (
        closed_billing.groupby("subscriber_id")
        .agg(
            n_tickets=("resolution_hours", "count"),
            avg_hours=("resolution_hours", "mean")
        )
        .reset_index()
    )

    result = result[
        result["avg_hours"] > overall_avg
    ].copy()

    result["avg_hours"] = (
        result["avg_hours"].round(2)
    )

    return result.sort_values(
        ["avg_hours", "subscriber_id"],
        ascending=[False, True]
    ).head(5).reset_index(drop=True)


# --------------------------------------------------
# PANDAS QUERY 07: TOP SUBSCRIBERS PER CITY
# --------------------------------------------------

def pandas_q07(subscribers):

    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    ).copy()

    df["row_num"] = (
        df.groupby("city").cumcount() + 1
    )

    df = df[df["row_num"] <= 3]

    return df[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr"
        ]
    ].reset_index(drop=True)


# --------------------------------------------------
# PANDAS QUERY 08: USAGE TREND
# --------------------------------------------------

def pandas_q08(usage):

    df = usage.copy()

    df["month"] = df["month"].astype(str)

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).copy()

    grouped = df.groupby("subscriber_id")["data_gb"]

    df["usage_sep_gb"] = grouped.shift(1)

    df["usage_change_pct"] = (
        (df["data_gb"] - df["usage_sep_gb"])
        / df["usage_sep_gb"]
        * 100.0
    )

    df.loc[
        df["usage_sep_gb"].isna()
        | (df["usage_sep_gb"] == 0),
        "usage_change_pct"
    ] = np.nan

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=1
            ).mean()
        )
    )

    october = df[
        df["month"].str.endswith("-10")
    ].copy()

    october = october.rename(
        columns={"data_gb": "usage_oct_gb"}
    )

    october["usage_change_pct"] = (
        october["usage_change_pct"].round(2)
    )

    october["usage_3m_avg_gb"] = (
        october["usage_3m_avg_gb"].round(2)
    )

    return october[
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb"
        ]
    ].sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


# --------------------------------------------------
# DUCKDB QUERY 07
# --------------------------------------------------

def duckdb_q07(subscribers):

    con = duckdb.connect()

    con.register("subscribers", subscribers)

    result = con.execute("""
        WITH ranked_subscribers AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,

                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC,
                             subscriber_id
                ) AS row_num,

                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,

                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,

                ROUND(
                    AVG(monthly_charges_inr) OVER (
                        PARTITION BY city
                    ),
                    2
                ) AS city_avg_charges_inr

            FROM subscribers
        )

        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr

        FROM ranked_subscribers

        WHERE row_num <= 3

        ORDER BY city, row_num
    """).df()

    con.close()

    return result


# --------------------------------------------------
# DUCKDB QUERY 08
# --------------------------------------------------

def duckdb_q08(usage):

    con = duckdb.connect()

    con.register("monthly_usage", usage)

    result = con.execute("""
        WITH monthly_windows AS (
            SELECT
                subscriber_id,
                month,
                data_gb,

                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS usage_sep_gb,

                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING
                    AND CURRENT ROW
                ) AS usage_3m_avg_gb

            FROM monthly_usage
        ),

        october_usage AS (
            SELECT
                subscriber_id,
                data_gb AS usage_oct_gb,
                usage_sep_gb,

                CASE
                    WHEN usage_sep_gb IS NULL
                      OR usage_sep_gb = 0
                    THEN NULL
                    ELSE
                        100.0 * (
                            data_gb - usage_sep_gb
                        ) / usage_sep_gb
                END AS usage_change_pct,

                usage_3m_avg_gb

            FROM monthly_windows
            WHERE CAST(month AS VARCHAR) LIKE '%-10'
        )

        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(usage_change_pct, 2)
                AS usage_change_pct,
            ROUND(usage_3m_avg_gb, 2)
                AS usage_3m_avg_gb

        FROM october_usage
        ORDER BY subscriber_id
    """).df()

    con.close()

    return result


# --------------------------------------------------
# EXECUTION TIME HELPERS
# --------------------------------------------------

def time_sqlite(con, query_name):

    query = read_query(query_name)

    start = time.perf_counter()

    con.execute(query).fetchall()

    return time.perf_counter() - start


def time_function(function):

    start = time.perf_counter()

    function()

    return time.perf_counter() - start


# --------------------------------------------------
# MAIN RECONCILIATION
# --------------------------------------------------

def main():

    os.makedirs("outputs", exist_ok=True)

    con = sqlite3.connect(DB_PATH)

    # Enable foreign keys on this connection.
    con.execute("PRAGMA foreign_keys = ON")

    try:

        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers", con
        )

        plans = pd.read_sql_query(
            "SELECT * FROM plans", con
        )

        tickets = pd.read_sql_query(
            "SELECT * FROM tickets", con
        )

        usage = pd.read_sql_query(
            "SELECT * FROM monthly_usage", con
        )

        # Six independent Pandas calculations.
        pandas_results = {
            "q02_plan_summary": pandas_q02(
                subscribers, plans
            ),

            "q03_plan_leftjoin": pandas_q03(
                subscribers, plans
            ),

            "q05_set_operations": pandas_q05(
                tickets
            ),

            "q06_slow_billing_subscribers": pandas_q06(
                tickets
            ),

            "q07_top_per_city": pandas_q07(
                subscribers
            ),

            "q08_usage_trend": pandas_q08(
                usage
            )
        }

        comparisons = []

        for query_name, pandas_result in pandas_results.items():

            sql_result = read_sql_output(query_name)

            comparisons.append(
                compare_dataframes(
                    sql_result,
                    pandas_result,
                    query_name,
                    "pandas"
                )
            )

        # Additional DuckDB comparison for q07.
        duckdb_result = duckdb_q07(subscribers)

        comparisons.append(
            compare_dataframes(
                read_sql_output("q07_top_per_city"),
                duckdb_result,
                "q07_top_per_city",
                "duckdb"
            )
        )

        reconciliation = pd.DataFrame(comparisons)

        reconciliation.to_csv(
            "outputs/sql_pandas_reconciliation.csv",
            index=False
        )

        # q01 without LIMIT and OFFSET.
        q01 = read_query("q01_filter")

        q01_unpaged = re.sub(
            r"LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$",
            "",
            q01,
            flags=re.I
        )

        unpaged_count = len(
            con.execute(q01_unpaged).fetchall()
        )

        with open(
            "outputs/q01_unpaged_rows.txt",
            "w",
            encoding="utf-8"
        ) as file:
            file.write(f"{unpaged_count}\n")

        # Compare execution time for q07 and q08.
        timing_results = []

        # SQLite.
        for query_name in [
            "q07_top_per_city",
            "q08_usage_trend"
        ]:

            seconds = time_sqlite(con, query_name)

            timing_results.append({
                "engine": "sqlite",
                "query": query_name,
                "seconds": seconds
            })

        # Pandas.
        pandas_functions = {
            "q07_top_per_city": lambda: pandas_q07(
                subscribers
            ),

            "q08_usage_trend": lambda: pandas_q08(
                usage
            )
        }

        for query_name, function in pandas_functions.items():

            seconds = time_function(function)

            timing_results.append({
                "engine": "pandas",
                "query": query_name,
                "seconds": seconds
            })

        # DuckDB.
        duckdb_functions = {
            "q07_top_per_city": lambda: duckdb_q07(
                subscribers
            ),

            "q08_usage_trend": lambda: duckdb_q08(
                usage
            )
        }

        for query_name, function in duckdb_functions.items():

            seconds = time_function(function)

            timing_results.append({
                "engine": "duckdb",
                "query": query_name,
                "seconds": seconds
            })

        timing_df = pd.DataFrame(timing_results)

        timing_df.to_csv(
            "outputs/engine_comparison.csv",
            index=False
        )

        print("\nRECONCILIATION RESULTS:")
        print(reconciliation.to_string(index=False))

        print("\nALL RECONCILIATION MATCHES:")
        print(reconciliation["match"].all())

        print("\nQ01 UNPAGED ROW COUNT:")
        print(unpaged_count)

        print("\nENGINE COMPARISON:")
        print(timing_df.to_string(index=False))

        print("\nSAVED OUTPUT FILES:")
        print("outputs/sql_pandas_reconciliation.csv")
        print("outputs/q01_unpaged_rows.txt")
        print("outputs/engine_comparison.csv")

    finally:
        con.close()


if __name__ == "__main__":
    main()
