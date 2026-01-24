# AI-Powered Tourism Analytics & Heritage Preservation

## Overview
This project solves two critical tourism challenges:
1.  **Heritage Structure Classification**: Automatically classifying historical monuments using **EfficientNetB0** (Deep Learning).
2.  **Tourism Recommendation System**: Personalized destination suggestions using Collaborative Filtering & FAISS.

## Key Features (Enterprise Grade)
- **Decoupled Architecture**: API Logic is separated from Model Serving for scalability.
- **MLOps Integration**:
    - **Experiment Tracking**: All runs logged to MLflow.
    - **Model Registry**: Version control for model artifacts.
    - **Tracing**: Detailed latency breakdown for API requests.
    - **Data Quality**: Automated schema & null checks before training.
- **Frontend Demo**: Interactive **Streamlit** UI.
- **Optimized for M1/M2**: Built with `tensorflow-metal` for Apple Silicon acceleration.

## Architecture

```
.
├── .github/workflows/  # CI/CD
├── data/               # Data management
├── docs/               # Documentation
├── mlruns/             # MLflow Tracking Store
├── models/             # Serialized model artifacts
├── src/                # Application source code
│   ├── api/            # FastAPI service (Backend)
│   ├── app.py          # Streamlit App (Frontend)
│   ├── data/           # Data loaders & generators
│   ├── models/         # EfficientNetB0 & FAISS implementations
│   └── pipelines/      # MLflow-enabled Training scripts
├── Makefile            # Automation commands
└── tests/              # Unit tests
```

## Setup & Installation

### Prerequisites
- Python 3.10
- Mac M1/M2 (Recommended for this configuration)

### 1. Installation

```bash
# Clone the repository
git clone git@github.com:kk5190/ai-powered-tourism-analytics.git
cd ai-powered-tourism-analytics

# Install dependencies (Optimized for Mac M1)
make install
```

### 2. Training Models

Run the training pipelines. This automatically logs experiments to MLflow.

```bash
# Train Computer Vision Model (EfficientNetB0)
make train-vision

# Train Recommender System
make train-recommender
```

### 3. Running the Application

This project runs as a decoupled system. You need to run 3 separate components:

**Terminal 1: Model Server** (Hosts the deep learning model)
```bash
make serve-model
```

**Terminal 2: API Backend** (FastAPI)
```bash
make serve
```

**Terminal 3: Frontend UI** (Streamlit)
```bash
make ui
```

### 4. Experiment Tracking (MLOps)

To view training runs, models, and latency traces:

```bash
mlflow ui
```
Open `http://localhost:5000`.

## API Docs
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDocs**: `http://localhost:8000/redoc`

## Development
- **Run Tests**: `make test`
