# AI-Powered Tourism Analytics & Heritage Preservation

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16-orange.svg)](https://tensorflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688.svg)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-Managed-blue)](https://mlflow.org)

## Overview

A scalable, enterprise-grade Machine Learning system designed to modernize the tourism industry. This project implements a **Decoupled Architecture** to solve two core problems:
1.  **Heritage Preservation**: Automated classification of historical structures using Deep Learning (EfficientNetB0).
2.  **Smart Tourism**: Personalized destination recommendations using Collaborative Filtering and Vector Search (FAISS).

This repository demonstrates the transition from experimental notebooks to a production-ready application with full **MLOps integration**.

## Key Features

*   **Microservices Architecture**: Separate services for API Gateway (FastAPI) and Model Inference (MLflow Serving).
*   **Production-Ready MLOps**:
    *   **Experiment Tracking**: Full lineage of parameters and metrics via MLflow.
    *   **Model Registry**: Versioned model management.
    *   **Distributed Tracing**: Granular latency monitoring for API spans.
    *   **Data Gates**: Automated schema validation to prevent training on corrupted data.
*   **Hardware Optimization**: Accelerated training on Apple Silicon (M1/M2) using `tensorflow-metal`.
*   **Interactive UI**: User-friendly Streamlit dashboard for stakeholders.

## Architecture

The system follows a modern data science project structure:

```
.
├── .github/workflows/  # CI/CD Pipelines
├── data/               # Data Lake (Raw & Processed)
├── docs/               # Project Documentation & Capstone Reports
├── mlruns/             # MLflow Tracking Store
├── src/                # Source Code
│   ├── api/            # API Service Layer
│   ├── app.py          # Frontend Application
│   ├── data/           # ETL & Data Loaders
│   ├── models/         # Model Definitions (EfficientNet, Recommender)
│   └── pipelines/      # ML Training Workflows
├── Makefile            # Build Automation
└── requirements.txt    # Production Dependencies
```

## Quick Start

### 1. Installation

```bash
make install
```

### 2. Training Models
Train the models using the automated pipelines. Metadata is automatically logged to the local MLflow server.

```bash
# Train Computer Vision Model
make train-vision

# Train Recommender System (includes Data Validation)
make train-recommender
```

### 3. Running the System
The application runs as a distributed system across 3 components:

**Terminal 1: Model Server** (Inference Engine)
```bash
make serve-model
```

**Terminal 2: API Gateway** (Backend)
```bash
make serve
```

**Terminal 3: User Interface** (Frontend)
```bash
make ui
```

## Documentation
*   **Engineering Case Study**: [docs/ENGINEERING_WRITEUP.md](docs/ENGINEERING_WRITEUP.md)
*   **Capstone Report**: [docs/AIML_CAPSTONE_SUBMISSION.md](docs/AIML_CAPSTONE_SUBMISSION.md)
*   **API Documentation**: Available at `/docs` (Swagger UI) when the API is running.

## License
MIT License
