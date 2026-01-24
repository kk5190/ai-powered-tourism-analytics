# AI-Powered Tourism Analytics & Heritage Preservation

## Overview
This project transforms a legacy notebook-based solution into an enterprise-grade Machine Learning system. It solves two critical tourism challenges:
1.  **Heritage Structure Classification**: Automatically classifying historical monuments using Deep Learning (Computer Vision).
2.  **Tourism Recommendation System**: Personalized destination suggestions using Collaborative Filtering.

## Architecture

The project is structured as a modular Python package with clearly defined layers:

```
.
├── data/               # Data management
│   ├── raw/            # Raw datasets (User provided)
│   └── processed/      # Transformations
├── docs/               # Documentation
├── models/             # Serialized model artifacts
├── notebooks/          # Exploratory analysis
├── src/                # Application source code
│   ├── api/            # FastAPI service
│   ├── data/           # Data loaders & generators
│   ├── models/         # Model definitions (VGG16, Item-Item CF)
│   └── pipelines/      # Training workflows
└── tests/              # Unit tests
```

## Setup & Installation

### Prerequisites
- Python 3.9+
- Docker (optional)

### 1. Installation

```bash
# Clone the repository
git clone <repo-url>
cd ai-powered-tourism-analytics

# Install dependencies
make install
```

### 2. Data Setup

**IMPORTANT**: You must populate the `data/raw/` directory with your datasets.

- **Vision Data**: Place image folders in `data/raw/vision/`.
  Structure: `data/raw/vision/<class_name>/<image>.jpg`
- **Recommender Data**: Place CSV/Excel files in `data/raw/recommender/`.
  Scanning for: `tourism_rating.csv`, `user.csv`, `tourism_with_id.xlsx`

*Note: If data is missing, the system will automatically generate mock data for demonstration purposes.*

### 3. Training Models

Run the training pipelines to train models and generate artifacts in `models/`.

```bash
# Train Computer Vision Model
make train-vision

# Train Recommender System
make train-recommender
```

### 4. Running the API

Start the FastAPI server to serve predictions.

```bash
make serve
```

The API will be available at `http://localhost:8000`.
- **Docs**: `http://localhost:8000/docs`

## Usage

### Heritage Classification Endpoint
`POST /predict/classify`
- **Input**: Image file (JPG/PNG)
- **Output**: JSON with predicted class and confidence.

### Recommendation Endpoint
`POST /predict/recommend`
- **Input**: JSON `{"place_name": "Monumen Nasional", "top_n": 5}`
- **Output**: List of recommended places.

## Development

- **Run Tests**: `make test`
- **Docker Build**: `docker build -t tourism-ai .`
