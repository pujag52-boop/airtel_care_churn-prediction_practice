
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

