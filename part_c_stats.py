
# Part C — Task 1: Descriptives and Outlier Detection

from pathlib import Path
import pandas as pd
import numpy as np

# Project paths
ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

# Load clean tickets
tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")

# Keep only closed tickets
closed = tickets.loc[
    tickets["resolution_hours"].notna()
].copy()

values = closed["resolution_hours"].astype(float)

# Descriptive statistics
descriptive_values = {
    "n": len(values),
    "mean": values.mean(),
    "median": values.median(),
    "std_sample": values.std(ddof=1),
    "std_population": values.std(ddof=0),
    "skew": values.skew(),
    "q1": values.quantile(0.25),
    "q3": values.quantile(0.75)
}

descriptives = pd.DataFrame(
    list(descriptive_values.items()),
    columns=["metric", "value"]
)

descriptives.to_csv(
    OUTPUTS / "descriptives.csv",
    index=False
)

# Outlier detection using IQR
q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

outlier_rows = []

for multiplier in [1.0, 1.5, 3.0]:
    upper_fence = q3 + multiplier * iqr

    count = int((values > upper_fence).sum())

    outlier_rows.append({
        "method": "IQR",
        "parameter": multiplier,
        "count": count
    })

# Outlier detection using population z-score
population_std = values.std(ddof=0)

z_scores = (
    values - values.mean()
) / population_std

z_count = int((z_scores.abs() > 3).sum())

outlier_rows.append({
    "method": "z-score",
    "parameter": 3,
    "count": z_count
})

outliers = pd.DataFrame(
    outlier_rows,
    columns=["method", "parameter", "count"]
)

outliers.to_csv(
    OUTPUTS / "outliers.csv",
    index=False
)

# Display results
print("PART C — TASK 1 COMPLETED")

print("\nDESCRIPTIVE STATISTICS:")
print(descriptives.to_string(index=False))

print("\nOUTLIER RESULTS:")
print(outliers.to_string(index=False))

print("\nSAVED FILES:")
print("descriptives.csv:", (OUTPUTS / "descriptives.csv").exists())
print("outliers.csv:", (OUTPUTS / "outliers.csv").exists())

# Part C — Task 2: Sampling and Central Limit Theorem

import json

# Three sampling methods
srs = closed.sample(400, random_state=7)

stratified = (
    closed.groupby("city", group_keys=False)
    .sample(frac=400 / len(closed), random_state=7)
)

convenience = (
    closed.sort_values(["city", "ticket_id"])
    .head(400)
)

# Population statistics
population_mean = values.mean()
population_city_share = closed["city"].value_counts(normalize=True)

# Calculate sampling errors and city TVD
sampling_rows = []

samples = {
    "srs": srs,
    "stratified": stratified,
    "convenience": convenience
}

for method, sample in samples.items():
    sample_mean = sample["resolution_hours"].mean()
    mean_error = abs(sample_mean - population_mean)

    sample_city_share = sample["city"].value_counts(normalize=True)

    all_cities = population_city_share.index.union(
        sample_city_share.index
    )

    city_tvd = 0.5 * (
        sample_city_share.reindex(all_cities, fill_value=0)
        - population_city_share.reindex(all_cities, fill_value=0)
    ).abs().sum()

    sampling_rows.append({
        "method": method,
        "n": len(sample),
        "mean_error": mean_error,
        "city_tvd": city_tvd
    })

sampling_results = pd.DataFrame(
    sampling_rows,
    columns=["method", "n", "mean_error", "city_tvd"]
)

sampling_results.to_csv(
    OUTPUTS / "sampling.csv",
    index=False
)

# Central Limit Theorem simulation
rng = np.random.default_rng(42)

sample_means = []

for _ in range(500):
    drawn_sample = rng.choice(
        values.to_numpy(),
        size=50,
        replace=True
    )
    sample_means.append(drawn_sample.mean())

empirical_sd = float(np.std(sample_means, ddof=0))
theoretical_se = float(values.std(ddof=0) / np.sqrt(50))

clt_results = {
    "empirical_sd_of_means": empirical_sd,
    "theoretical_se": theoretical_se,
    "ratio": float(empirical_sd / theoretical_se),
    "skew_of_means": float(pd.Series(sample_means).skew()),
    "skew_of_population": float(values.skew())
}

with open(OUTPUTS / "clt.json", "w") as file:
    json.dump(clt_results, file, indent=4)

# Display results
print("PART C — TASK 2 COMPLETED")

print("\nSAMPLING RESULTS:")
print(sampling_results.to_string(index=False))

print("\nCLT RESULTS:")
print(json.dumps(clt_results, indent=4))

print("\nSAVED FILES:")
print("sampling.csv:", (OUTPUTS / "sampling.csv").exists())
print("clt.json:", (OUTPUTS / "clt.json").exists())

# Part C — Task 3: Five Hypothesis Tests

from scipy import stats

alpha = 0.05
test_results = []

# T1: One-sample t-test
# H0: Mean resolution time = 24 hours

n1 = len(values)
mean1 = values.mean()
std1 = values.std(ddof=1)

t1_stat = (mean1 - 24) / (std1 / np.sqrt(n1))
t1_df = n1 - 1
t1_p = 2 * stats.t.sf(abs(t1_stat), df=t1_df)

test_results.append({
    "test_id": "T1",
    "description": "One-sample t-test: mean resolution hours = 24",
    "statistic": t1_stat,
    "df": t1_df,
    "p_value": t1_p,
    "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0"
})

# T2: Two-sample t-test
# H0: Weekday and weekend mean resolution times are equal

tickets = pd.read_csv(ROOT / "data" / "clean" / "tickets.csv")

closed_tickets = tickets.loc[
    tickets["resolution_hours"].notna()
].copy()

closed_tickets["created_at"] = pd.to_datetime(
    closed_tickets["created_at"]
)

weekday = closed_tickets.loc[
    closed_tickets["created_at"].dt.dayofweek < 5,
    "resolution_hours"
].astype(float)

weekend = closed_tickets.loc[
    closed_tickets["created_at"].dt.dayofweek >= 5,
    "resolution_hours"
].astype(float)

n_weekday = len(weekday)
n_weekend = len(weekend)

t2_stat = (
    weekday.mean() - weekend.mean()
) / np.sqrt(
    weekday.var(ddof=1) / n_weekday
    + weekend.var(ddof=1) / n_weekend
)

t2_df = n_weekday + n_weekend - 2
t2_p = 2 * stats.t.sf(abs(t2_stat), df=t2_df)

test_results.append({
    "test_id": "T2",
    "description": "Two-sample t-test: weekday vs weekend",
    "statistic": t2_stat,
    "df": t2_df,
    "p_value": t2_p,
    "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0"
})

# T3: Paired t-test
# H0: Mean paired difference = 0

agents = pd.read_csv(ROOT / "data" / "agents.csv")

differences = (
    agents["hours_before"].astype(float)
    - agents["hours_after"].astype(float)
)

n3 = len(differences)
mean_diff = differences.mean()
std_diff = differences.std(ddof=1)

t3_stat = mean_diff / (std_diff / np.sqrt(n3))
t3_df = n3 - 1
t3_p = 2 * stats.t.sf(abs(t3_stat), df=t3_df)

test_results.append({
    "test_id": "T3",
    "description": "Paired t-test: agent hours before vs after",
    "statistic": t3_stat,
    "df": t3_df,
    "p_value": t3_p,
    "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0"
})

# T4: One-way ANOVA
# H0: Mean resolution hours are equal across four metro cities

metro_cities = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

city_groups = [
    closed_tickets.loc[
        closed_tickets["city"] == city,
        "resolution_hours"
    ].astype(float).to_numpy()
    for city in metro_cities
]

f_stat, t4_p = stats.f_oneway(*city_groups)
t4_df = 3

test_results.append({
    "test_id": "T4",
    "description": "One-way ANOVA: resolution hours across metro cities",
    "statistic": f_stat,
    "df": t4_df,
    "p_value": t4_p,
    "decision": "reject_H0" if t4_p < alpha else "fail_to_reject_H0"
})

# T5: Chi-square test of independence
# H0: Channel mix does not depend on city

metro_tickets = closed_tickets.loc[
    closed_tickets["city"].isin(metro_cities)
]

contingency_table = pd.crosstab(
    metro_tickets["city"],
    metro_tickets["channel"]
)

chi2_stat, t5_p, t5_df, expected = stats.chi2_contingency(
    contingency_table
)

test_results.append({
    "test_id": "T5",
    "description": "Chi-square test: city vs support channel",
    "statistic": chi2_stat,
    "df": t5_df,
    "p_value": t5_p,
    "decision": "reject_H0" if t5_p < alpha else "fail_to_reject_H0"
})

# Save hypothesis test results
hypothesis_results = pd.DataFrame(
    test_results,
    columns=[
        "test_id",
        "description",
        "statistic",
        "df",
        "p_value",
        "decision"
    ]
)

hypothesis_results.to_csv(
    OUTPUTS / "hypothesis_tests.csv",
    index=False
)

# Display results
print("PART C — TASK 3 COMPLETED")
print("\nHYPOTHESIS TEST RESULTS:")
print(hypothesis_results.to_string(index=False))

print("\nSAVED FILE:")
print(
    "hypothesis_tests.csv:",
    (OUTPUTS / "hypothesis_tests.csv").exists()
)

# Part C — Task 4: Confidence Intervals and Error Rates

# 95% Confidence Intervals for four metro cities

confidence_rows = []

for city in metro_cities:
    city_values = closed_tickets.loc[
        closed_tickets["city"] == city,
        "resolution_hours"
    ].astype(float)

    n = len(city_values)
    mean = city_values.mean()
    sample_std = city_values.std(ddof=1)

    critical_value = stats.t.ppf(
        0.975,
        df=n - 1
    )

    margin_error = (
        critical_value * sample_std / np.sqrt(n)
    )

    confidence_rows.append({
        "city": city,
        "n": n,
        "mean": mean,
        "ci_low": mean - margin_error,
        "ci_high": mean + margin_error
    })

confidence_results = pd.DataFrame(
    confidence_rows,
    columns=["city", "n", "mean", "ci_low", "ci_high"]
)

confidence_results.to_csv(
    OUTPUTS / "confidence_intervals.csv",
    index=False
)

# Simulated Type I and Type II Error Rates

error_rate_rows = []

population_values = values.to_numpy()

for true_mean, sample_size in [
    (24, 40),
    (28, 40),
    (24, 160),
    (28, 160)
]:
    # Shift population so its mean equals true_mean
    shifted_population = (
        population_values
        - population_values.mean()
        + true_mean
    )

    # Fresh random generator for each scenario
    rng = np.random.default_rng(11)

    rejections = 0
    critical_value = stats.t.ppf(
        0.975,
        df=sample_size - 1
    )

    # Run 2,000 simulated studies
    for _ in range(2000):
        sample = rng.choice(
            shifted_population,
            size=sample_size,
            replace=True
        )

        sample_mean = sample.mean()
        sample_std = sample.std(ddof=1)

        t_statistic = (
            sample_mean - 24
        ) / (
            sample_std / np.sqrt(sample_size)
        )

        if abs(t_statistic) > critical_value:
            rejections += 1

    rejection_rate = rejections / 2000

    error_rate_rows.append({
        "true_mean": true_mean,
        "sample_size": sample_size,
        "rejection_rate": rejection_rate
    })

error_rate_results = pd.DataFrame(
    error_rate_rows,
    columns=["true_mean", "sample_size", "rejection_rate"]
)

error_rate_results.to_csv(
    OUTPUTS / "error_rates.csv",
    index=False
)

# Display results
print("PART C — TASK 4 COMPLETED")

print("\nCONFIDENCE INTERVALS:")
print(confidence_results.to_string(index=False))

print("\nERROR RATES:")
print(error_rate_results.to_string(index=False))

print("\nSAVED FILES:")
print(
    "confidence_intervals.csv:",
    (OUTPUTS / "confidence_intervals.csv").exists()
)
print(
    "error_rates.csv:",
    (OUTPUTS / "error_rates.csv").exists()
)
