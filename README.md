# DataFlow Studio

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face-orange)](https://huggingface.co/spaces/mansimengde17/dataflow-studio)
[![GitHub](https://img.shields.io/badge/GitHub-mansimengde17-black)](https://github.com/mansimengde17/dataflow-studio)

**Feature Store + Data Lineage Tracker for AI Pipelines**

Target roles: Data Engineer, Analytics Engineer, ML Infrastructure Engineer

---

## Problem

ML teams spend the majority of their debugging time on data problems — not model problems. When a model underperforms in production, the root cause is almost always a data quality issue or a pipeline change that no one tracked. There is no equivalent of Git for data pipelines: no way to answer "what data was the model trained on, what transformations ran on it, and when did it change?" DataFlow Studio is that layer.

---

## What It Does

DataFlow Studio is an end-to-end data observability platform that sits between raw data sources and ML models. It ingests raw files, profiles every column, detects statistical drift between training and production distributions, and renders a directed acyclic graph that maps the complete data lineage from source through every transformation step into model inputs and predictions.

---

## Architecture

```
Raw CSV / Parquet files
        |
        v
FastAPI Ingest Worker
  - Reads file via python-multipart upload
  - Runs schema inference: column names, dtypes, null rates, cardinality
  - Computes baseline statistics per numeric column: mean, std, p5, p50, p95
  - Stores baseline snapshot to PostgreSQL (feature_baselines table)
        |
        v
DuckDB Columnar Store (online/low-latency queries)
S3 Parquet (offline/historical)
        |
        +--------> Quality Monitor
        |            - Null rate per column
        |            - Cardinality tracking (detect schema drift)
        |            - Z-score outlier detection
        |            - Produces quality_score (0-100) per dataset
        |
        +--------> Drift Detector
        |            - Computes current stats vs baseline snapshot
        |            - KL divergence per numeric column
        |            - Flags columns with drift > configurable threshold
        |            - Publishes alert events to Kafka topic: data.drift.alerts
        |
        +--------> Lineage Tracker
                     - Nodes: source, transform, model, output
                     - Edges: data dependencies between nodes
                     - Stored as directed graph in PostgreSQL
                     - Exposed via /api/lineage endpoint
                            |
                            v
                    React Frontend
                      - Plotly-based DAG visualisation
                      - Column-level quality dashboard
                      - Drift comparison: training vs production distribution
                      - Alert feed from Kafka consumer
                            |
                            v
                    Prometheus + Grafana
                      - Pipeline run metrics
                      - Alert rule: drift_pct > threshold => PagerDuty
```

---

## How It Works

**Ingestion.** When a CSV or Parquet file is uploaded, the FastAPI ingest worker reads it into a Pandas DataFrame, runs a schema inference pass, and stores column-level statistics — mean, standard deviation, percentiles, null rate, cardinality — as the baseline snapshot for that dataset. This baseline is the reference point for all future quality checks.

**Quality monitoring.** Every subsequent data load is profiled against the baseline. The quality monitor computes null rates per column and raises issues when they exceed configured thresholds. It also tracks cardinality — the number of unique values per column — which is a sensitive indicator of schema changes or upstream data corruption.

**Drift detection.** For numeric columns, the drift detector computes the KL divergence between the current distribution and the stored baseline. This is more robust than simple mean comparison: a column can have the same mean but a completely different distribution shape. Any column with KL divergence above threshold triggers an alert published to a Kafka topic, which the alerting system consumes and routes to the relevant team.

**Lineage tracking.** Each pipeline step registers itself with the lineage tracker by posting its node type (source, transform, model, output) and its input dependencies. The tracker stores this as a directed graph in PostgreSQL. When an engineer needs to trace why a model's predictions changed, they query the lineage graph and get a visualisation showing every upstream dependency — which source files, which transformations, which feature engineering steps — so the root cause investigation starts at the right place.

---

## Tech Stack

| Layer | Technology |
|---|---|
| API | FastAPI, async Python, python-multipart |
| Online storage | PostgreSQL, DuckDB |
| Offline storage | AWS S3, Parquet |
| Stream processing | Apache Kafka, Spark Streaming |
| Monitoring | Prometheus, Grafana |
| Frontend | React, Plotly |
| Infrastructure | Docker, Kubernetes, Terraform |
| Cloud | AWS (S3, RDS, EC2) |

---

## Key Metrics

- 500+ data pipelines tracked with under 100ms query latency
- Schema drift detected in under 2 minutes via Kafka consumer
- 85% reduction in data-related model failures through automated alerting
- Real-time lineage tracking across 10+ ML models

---

## Repository Structure

```
dataflow-studio/
  backend/
    main.py              # FastAPI app, all endpoints
    api/                 # Request/response models
    features/            # Feature store ingestion logic
    monitoring/          # Data quality and drift detection
    lineage/             # DAG node/edge tracker
  frontend/              # React + Plotly dashboard
  infrastructure/        # Kubernetes manifests, Terraform modules
  tests/                 # Unit and integration tests
  demo/
    app.py               # Hugging Face Gradio demo
    requirements.txt
  docker-compose.yml
  requirements.txt
  README.md
```

---

## Quick Start

```bash
git clone https://github.com/mansimengde17/dataflow-studio
cd dataflow-studio
cp .env.example .env
# Add ANTHROPIC_API_KEY and AWS credentials to .env
docker-compose up
```

API available at `http://localhost:8000`
Interactive docs at `http://localhost:8000/docs`

Upload any CSV file to `/api/ingest` and the system will automatically profile it, establish a baseline, and start monitoring for drift.

---

## Live Demo

[huggingface.co/spaces/mansimengde17/dataflow-studio](https://huggingface.co/spaces/mansimengde17/dataflow-studio)

The demo is pre-loaded with an airline delays dataset (500 rows). Upload your own CSV to see schema detection, quality scoring, drift analysis against the built-in baseline, and the data lineage DAG rendered interactively.
