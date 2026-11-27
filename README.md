# ⚡ SmartEnergy Monitor

### Household Electricity Consumption Anomaly Detection

SmartEnergy Monitor is a collaborative data and machine learning project designed to detect abnormal patterns in household electricity consumption.

The project uses historical electricity consumption data to build a complete pipeline, from raw data ingestion to anomaly detection and visualization.

## 🎯 Project Objectives

- Ingest household electricity consumption data.
- Build a scalable data pipeline using Snowflake.
- Implement a Medallion Architecture (Bronze, Silver, Gold).
- Transform and aggregate raw measurements using dbt.
- Prepare features for machine learning models.
- Detect abnormal electricity consumption patterns.
- Track machine learning experiments using MLflow.
- Expose anomaly detection results through an API and dashboard.

## 🏗️ Architecture

```text
                 UCI DATASET
                      |
                      v
               PYTHON INGESTION
                      |
                      v
                 SNOWFLAKE
                      |
          +-----------+-----------+
          |           |           |
        BRONZE      SILVER       GOLD
          |           |           |
       Raw Data    Clean Data   Aggregated
                                  Features
                                     |
                                     v
                                  ML LAYER
                                     |
                         +-----------+-----------+
                         |           |           |
                    Isolation     LOF        Z-Score
                     Forest
                         |
                         v
                       MLflow
                         |
                         v
                  ANOMALY RESULTS
                         |
                         v
                      FastAPI
                         |
                         v
                     Streamlit
```

## 🛠️ Technologies

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Warehouse | Snowflake |
| Data Transformation | dbt |
| Data Processing | Snowflake SQL |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow |
| Backend | FastAPI |
| Dashboard | Streamlit, Plotly |
| Version Control | Git, GitHub |

## 📊 Dataset

**Individual Household Electric Power Consumption**

Source: UCI Machine Learning Repository.

The dataset contains approximately 2 million measurements recorded at one-minute intervals.

Main variables:

- Global Active Power
- Global Reactive Power
- Voltage
- Global Intensity
- Sub Metering 1
- Sub Metering 2
- Sub Metering 3

The original dataset contains missing measurements represented by `?`.

It does not provide ground-truth anomaly labels. Synthetic anomalies will therefore be used for model evaluation and must be clearly distinguished from real observations.

## 🗂️ Project Structure

```text
smart-energy-monitor/
│
├── data/
│   └── raw/
│
├── ingestion/
│   ├── __init__.py
│   ├── connection.py
│   └── load_data.py
│
├── warehouse/
│   ├── dbt_project.yml
│   ├── models/
│   │   ├── sources.yml
│   │   ├── silver/
│   │   │   └── stg_energy_consumption.sql
│   │   ├── gold/
│   │   │   ├── energy_features.sql
│   │   │   └── schema.yml
│   │   └── ml/
│   │       └── energy_training_dataset.sql
│   │
│   └── macros/
│       └── generate_schema_name.sql
│
├── ml/
│
├── api/
│
├── dashboard/
│
├── tests/
│
├── docs/
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 🔄 Data Engineering Pipeline

The project follows a Medallion Architecture.

### 1. Bronze Layer — Raw Data

Raw data is loaded into Snowflake using Python and the Snowflake Connector.

Main table:

`SMARTENERGY_DB.BRONZE.RAW_ENERGY_CONSUMPTION_RAW`

Responsibilities:
- Upload the source file to a Snowflake stage.
- Load data using `COPY INTO`.
- Preserve the original raw values.

### 2. Silver Layer — Data Cleaning

dbt and Snowflake SQL are used to clean and transform the raw measurements.

Main model:

`SMARTENERGY_DB.SILVER.STG_ENERGY_CONSUMPTION`

Transformations:
- Convert dates and times.
- Convert measurements into numeric types.
- Handle missing and invalid values.
- Preserve missing measurements as NULL.

### 3. Gold Layer — Feature Engineering

Measurements are aggregated into ten-minute windows.

Main model:

`SMARTENERGY_DB.GOLD.ENERGY_FEATURES`

Features include:
- Average active power.
- Minimum and maximum active power.
- Standard deviation.
- Average voltage and intensity.
- Average sub-metering values.
- Measurement completeness indicators.

### 4. ML Layer — Training Dataset

A dedicated view is exposed for the machine learning component.

Main view:

`SMARTENERGY_DB.ML.ENERGY_TRAINING_DATASET`

This view excludes windows without valid average active power measurements.

## 🤖 Machine Learning

Planned anomaly detection approaches:

- Isolation Forest
- Local Outlier Factor (LOF)
- Z-score

MLflow will be used to track:
- Model parameters.
- Experiments.
- Evaluation metrics.
- Model versions.

Since the original dataset has no anomaly labels, synthetic anomalies will be introduced for evaluation.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <REPOSITORY_URL>
cd smart-energy-monitor
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file using `.env.example` as a template.

Example:

```env
SNOWFLAKE_ACCOUNT=
SNOWFLAKE_USER=
SNOWFLAKE_PASSWORD=
SNOWFLAKE_WAREHOUSE=SMARTENERGY_WH
SNOWFLAKE_DATABASE=SMARTENERGY_DB
SNOWFLAKE_SCHEMA=BRONZE
SNOWFLAKE_ROLE=SMARTENERGY_DEV_ROLE
```

Never commit `.env` or expose credentials.

## ❄️ Snowflake Configuration

The project uses the following Snowflake resources:

| Resource | Name |
|---|---|
| Database | SMARTENERGY_DB |
| Warehouse | SMARTENERGY_WH |
| Role | SMARTENERGY_DEV_ROLE |
| Bronze | BRONZE |
| Silver | SILVER |
| Gold | GOLD |
| ML | ML |

Each team member should use their own Snowflake credentials.

## 🚀 Running the Pipeline

### Python ingestion

From the project root:

```bash
python -m ingestion.load_data
```

### dbt commands

Check the dbt configuration:

```bash
dbt debug --project-dir warehouse
```

Parse the project:

```bash
dbt parse --project-dir warehouse
```

Run all models:

```bash
dbt run --project-dir warehouse
```

Run individual models:

```bash
dbt run --project-dir warehouse --select stg_energy_consumption

dbt run --project-dir warehouse --select energy_features

dbt run --project-dir warehouse --select energy_training_dataset
```

Run data quality tests:

```bash
dbt test --project-dir warehouse
```

Generate dbt documentation:

```bash
dbt docs generate --project-dir warehouse
```

## 👥 Team Organization

The project is divided into three main responsibilities.

| Component | Responsibility |
|---|---|
| Data Engineering | Python ingestion, Snowflake, dbt, data quality and feature preparation |
| ML / MLOps | Anomaly detection, model evaluation and MLflow |
| Backend / UI | FastAPI, Streamlit and visualization |

### Data Exchange

The main interface between Data Engineering and Machine Learning is:

`SMARTENERGY_DB.ML.ENERGY_TRAINING_DATASET`

The ML component will produce anomaly detection results for:

`SMARTENERGY_DB.ML.ANOMALY_RESULTS`

## 🔒 Security

- Never commit `.env`.
- Never commit passwords or Snowflake credentials.
- Use individual Snowflake accounts for team members.
- Use Git branches and pull requests for collaborative development.

## 📌 Project Status

| Component | Status |
|---|---|
| Dataset ingestion | Completed |
| Snowflake configuration | Completed |
| Bronze layer | Completed |
| Silver layer | Completed |
| Gold layer | Completed |
| ML training dataset | Completed |
| Anomaly detection models | In progress |
| MLflow integration | Planned |
| FastAPI | Planned |
| Streamlit dashboard | Planned |

## 📚 Documentation

Technical documentation and pipeline implementation details are available in the `docs/` directory.

---

**SmartEnergy Monitor**  
Collaborative Data Engineering & Machine Learning Project.
