
# Airtel Care Retention Desk

## Project Overview

Airtel Care Retention Desk is a data science project designed to analyze customer support tickets, identify customer churn patterns, and support customer retention decisions.

The project uses data ingestion, data validation, data cleaning, database management, statistical analysis, machine learning, and a Retrieval-Augmented Generation (RAG) based application.

The main objective is to transform raw customer data into meaningful insights and help identify customers who may be at risk of leaving the service.


## Project Workflow

### Part A — Ingest, Validate and Clean
Collect raw customer and support ticket data, validate data quality, and prepare clean datasets.

### Part B — SQLite Database and Subscriber Feature Table
Store project data in SQLite, execute SQL queries, and create a subscriber-level feature table.

### Part C — Statistics on Clean Tickets
Perform statistical analysis on the cleaned support ticket data.

### Part D — Churn Prediction Model
Build a machine learning model using the subscriber feature table to predict customer churn.

### Part E — RAG Application and Streamlit Interface
Build a Retrieval-Augmented Generation (RAG) application with guards and a Streamlit interface.


## Technology Stack

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Statistics:** SciPy
- **Machine Learning:** Scikit-learn, Imbalanced-learn
- **Database:** SQLite, DuckDB
- **Data Visualization:** Matplotlib, Seaborn
- **Application:** Streamlit
- **Testing:** Pytest
- **API Requests:** Requests


## Installation

### 1. Clone the repository

```bash
git clone https://github.com/pujag52-boop/airtel_care_churn-prediction_practice.git
```

### 2. Navigate to the project folder

```bash
cd airtel_care_churn-prediction_practice
```

### 3. Install required packages

```bash
python -m pip install -r requirements.txt
```

## Data Generation

Generate the synthetic project datasets by running the following command from the repository root:

```bash
python generate_data.py
```

Run this script only once. Do not manually modify the generated data files.

## Part B — Relational Layer and SQL Answers

### B-1. Query Engine Trade-offs and Set Operations

**Query engine choice for a 100-million-row nightly job**

For a large analytical workload of approximately 100 million rows, I would choose DuckDB for the nightly analytical queries. DuckDB is designed for analytical processing and can efficiently execute aggregations and window functions over large datasets.

The current benchmark was performed on a much smaller dataset, so these timings should not be treated as proof of performance at 100 million rows.

Measured execution times on the current dataset:

| Engine | Q07 (seconds) | Q08 (seconds) |
|---|---:|---:|
| SQLite | 0.013004 | 0.049767 |
| Pandas | 0.011169 | 0.491929 |
| DuckDB | 0.042037 | 0.046311 |

SQLite and Pandas were competitive for Q07 on this small dataset. DuckDB and SQLite were faster than Pandas for Q08. For a much larger analytical workload, DuckDB is my preferred choice because of its analytical query execution design.

**UNION versus UNION ALL**

The set-operation results were:

- UNION ALL: 1501
- UNION: 1261
- INTERSECT: 240
- Billing only (EXCEPT): 642

UNION ALL retains duplicate subscriber IDs when a subscriber appears in both billing and router results. UNION removes duplicates and returns distinct subscriber IDs.

The difference is 240, which matches the intersection count. Therefore:

1501 = 1261 + 240

UNION is appropriate when unique subscribers are required. UNION ALL is appropriate when duplicate occurrences must be preserved.

### B-2. Constraint Test Explanations

| Test | Mistake prevented | Downstream risk if allowed |
|---|---|---|
| fk_unknown_plan | Prevents a subscriber from referencing a plan that does not exist. | Subscriber records could refer to invalid plans, causing incorrect plan summaries and reporting. |
| pk_duplicate | Prevents duplicate subscriber IDs. | A subscriber could be represented more than once, causing incorrect counts and inconsistent customer records. |
| unique_phone | Prevents two subscribers from using the same phone number. | Customer identity could become ambiguous, leading to incorrect communication and support handling. |
| not_null_name | Prevents a subscriber record from having a missing name. | Customer records would be incomplete and could cause problems in reporting and customer-facing workflows. |
| fk_unknown_subscriber | Prevents a ticket from referencing a subscriber who does not exist. | Orphan tickets could not be reliably linked to customers, affecting support and retention analysis. |

All five invalid inserts raised `sqlite3.IntegrityError`. The defaults test also confirmed that a new subscriber receives country `India` and support_calls_30d `0` when those values are omitted.

## Part C — Statistical Evidence

### C-1: Descriptive Statistics and Outlier Detection
- Calculated descriptive statistics for closed tickets.
- Detected outliers using IQR and population z-score methods.
- Outputs: `descriptives.csv`, `outliers.csv`.

### C-2: Sampling and Central Limit Theorem
- Compared simple random, stratified, and convenience sampling.
- Simulated 500 sample means to demonstrate the Central Limit Theorem.
- Outputs: `sampling.csv`, `clt.json`.

### C-3: Hypothesis Testing
- Performed five hypothesis tests:
  - One-sample t-test
  - Two-sample t-test
  - Paired t-test
  - One-way ANOVA
  - Chi-square test
- Output: `hypothesis_tests.csv`.

### C-4: Confidence Intervals and Error Rates
- Calculated 95% confidence intervals for four metro cities.
- Simulated rejection rates for four statistical scenarios.
- Outputs: `confidence_intervals.csv`, `error_rates.csv`.

### C-5: Charts and Automated Tests
- Created city bar chart, resolution histogram, and subscriber correlation heatmap.
- Added automated chart tests using pytest.
- Test result: 3 passed.
- Output: `pytest_charts.txt`.
