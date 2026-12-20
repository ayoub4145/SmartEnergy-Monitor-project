# SmartEnergy Monitor

### Household Electricity Consumption Anomaly Detection

SmartEnergy Monitor is a collaborative data and machine learning project designed to detect abnormal patterns in household electricity consumption.

The project uses historical electricity consumption data to build a complete pipeline, from raw data ingestion to anomaly detection and visualization.

## Project Objectives

- Ingest household electricity consumption data.
- Build a scalable data pipeline using Snowflake.
- Implement a Medallion Architecture (Bronze, Silver, Gold).
- Transform and aggregate raw measurements using dbt.
- Prepare features for machine learning models.
- Detect abnormal electricity consumption patterns.
- Track machine learning experiments using MLflow.
- Expose anomaly detection results through an API and dashboard.

## Architecture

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

## Technologies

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

## Dataset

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

It does not provide ground-truth anomaly labels. Synthetic anomalies were therefore used for model evaluation and are clearly distinguished from real observations.

## Project Structure

```text
SmartEnergy-Monitor-project/
│
├── ingestion/                 # Python ingestion into Snowflake (Bronze)
│   ├── connection.py
│   └── load_data.py
│
├── warehouse/                 # dbt project (Silver, Gold, ML views)
│   ├── dbt_project.yml
│   ├── models/
│   │   ├── sources.yml
│   │   ├── silver/stg_energy_consumption.sql
│   │   ├── gold/energy_features.sql
│   │   └── ml/energy_training_dataset.sql
│   └── macros/generate_schema_name.sql
│
├── ml/                        # Anomaly detection and MLOps
│   ├── src/                   # features, models, training, prediction, Snowflake export
│   ├── notebooks/             # EDA, experiments, evaluation, integration
│   ├── models/                # final model artifact and manifest
│   ├── reports/               # exported MLflow runs
│   ├── tests/
│   └── requirements.txt
│
├── backend/                   # FastAPI application
│   ├── main.py                # endpoints
│   ├── repository.py          # Snowflake queries
│   ├── model_service.py       # model loading and prediction
│   ├── tests/                 # unit and Snowflake integration tests
│   ├── requirements.txt
│   └── README.md
│
├── dashboard/                 # Streamlit + Plotly dashboard
│   ├── app.py
│   └── api_client.py
│
├── .env.example
├── .gitignore
├── requirements.txt           # data engineering dependencies (dbt)
└── README.md
```

## Data Engineering Pipeline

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

## Machine Learning

Three anomaly detection approaches were implemented and compared:

- Isolation Forest
- Local Outlier Factor (LOF)
- Z-score

Since the original dataset has no anomaly labels, synthetic anomalies were injected for evaluation (power spikes, power drops, voltage shifts, power instability, multivariate anomalies).

The final model is **LOF** (`n_neighbors=50`, Manhattan distance), with a threshold calibrated for a 1% alert rate.

| Test metric | Value |
|---|---|
| Precision | 0.749 |
| Recall | 0.653 |
| F1-score | 0.698 |
| ROC AUC | 0.959 |
| Average precision | 0.765 |

MLflow is used to track parameters, metrics and runs. The final artifact is stored in `ml/models/anomaly_pipeline.joblib` with its metadata in `ml/models/model_manifest.json`.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ayoub4145/SmartEnergy-Monitor-project.git
cd SmartEnergy-Monitor-project
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt           # data engineering (dbt)
pip install -r backend/requirements.txt   # ML, API and dashboard
```

The final model requires `scikit-learn==1.9.1` (pinned in `ml/requirements.txt`).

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

## Snowflake Configuration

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

## Running the Pipeline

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

### Data Exchange

The main interface between Data Engineering and Machine Learning is:

`SMARTENERGY_DB.ML.ENERGY_TRAINING_DATASET`

The ML component writes anomaly detection results to:

`SMARTENERGY_DB.ML.ANOMALY_RESULTS`

### Anomaly detection pipeline

Score the validation and test periods with the final model and write the results to Snowflake:

```bash
python -m ml.src.pipeline --write
```

## Running the API and Dashboard

Prerequisites: a `.env` file filled from `.env.example`, and anomaly results written by the pipeline above.

```bash
# API (interactive documentation: http://localhost:8000/docs)
uvicorn backend.main:app --reload

# Dashboard, in a second terminal (http://localhost:8501)
streamlit run dashboard/app.py
```

Main endpoints:

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | API and model status (`?check_snowflake=true` also tests Snowflake) |
| GET | `/consumption` | Gold layer consumption |
| GET | `/anomalies` | Anomaly detection history |
| GET | `/anomalies/summary` | Volume and alert rate per split |
| POST | `/predict` | Anomaly score for 10-minute windows |
| GET | `/model/info` | Final model metadata |

Tests:

```bash
pytest backend/tests -q
```

Integration tests run against Snowflake when a `.env` is present, and are skipped otherwise. See `backend/README.md` for details.

## Security

- Never commit `.env`.
- Never commit passwords or Snowflake credentials.
- Use individual Snowflake accounts for team members.
- Use Git branches and pull requests for collaborative development.

## Project Status

| Component | Status |
|---|---|
| Dataset ingestion | Completed |
| Snowflake configuration | Completed |
| Bronze layer | Completed |
| Silver layer | Completed |
| Gold layer | Completed |
| ML training dataset | Completed |
| Anomaly detection models | Completed |
| MLflow integration | Completed |
| FastAPI | Completed |
| Streamlit dashboard | Completed |

## Documentation

- API and dashboard: `backend/README.md`
- Machine learning notebooks: `ml/notebooks/README.md`

---

**SmartEnergy Monitor**  
Collaborative Data Engineering & Machine Learning Project.
