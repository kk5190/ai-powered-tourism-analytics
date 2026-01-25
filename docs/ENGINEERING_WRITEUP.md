# Engineering Case Study: Scaling AI-Powered Tourism Analytics

**Role:** Staff Machine Learning Engineer  
**Tech Stack:** Python, TensorFlow (EfficientNet), FastAPI, MLflow, Docker, Streamlit

---

## 1. Executive Summary
This project demonstrates the transformation of a monolithic data science notebook into a scalable, fault-tolerant **Enterprise ML System**. The goal was to solve two key problems: **Heritage Site Identification** (Computer Vision) and **Personalized Trip Recommendations** (Collaborative Filtering), while adhering to strict MLOps standards for observability and reliability.

## 2. The Challenge: "Works on My Machine" vs. Production
The initial prototype was a single Jupyter Notebook. While functionally correct, it suffered from:
*   **Tight Coupling**: Model loading, inference, and API logic were entangled. A model crash would take down the entire service.
*   **Zero Observability**: No metrics on inference latency or model drift.
*   **Silent Failures**: The system would happily train on corrupted data, leading to production incidents.
*   **Hardware Inefficiency**: Training was unoptimized for Apple Silicon (M1/M2).

## 3. Architecture Evolution

### Phase 1: Modularization & Decoupling
I adopted a **Microservices-lite pattern** by decoupling the Model Serving layer from the API Gateway.
*   **API Gateway (FastAPI)**: Handles request validation, authentication (future), and business logic.
*   **Model Server (MLflow)**: Dedicated service for inference. This allows us to scale the compute-heavy vision model independently of the I/O-bound API.
*   **Communication**: synchronous HTTP (REST) for simplicity, with potential to move to gRPC/Kafka for higher throughput.

### Phase 2: MLOps & Observability
To operate at a "Google Scale" reliability, "flying blind" was not an option.
*   **Distributed Tracing**: Implemented `@mlflow.trace` to capture millisecond-level breakdown of specific spans (Preprocessing vs. Inference vs. Postprocessing).
*   **Model Registry**: Enforced version control for model artifacts. We never deploy "latest"; we deploy a specific, vetted version digest.

### Phase 3: Reliability Engineering (Data Gates)
I implemented a **Data Quality Gate** (TFDV-style) that runs before every training job.
*   **Schema Validation**: Ensures all expected columns exist.
*   **Null Checks**: Fails the pipeline if null rates exceed 5% (Preventing "Garbage In, Garbage Out").
*   **Impact**: Prevents wasted GPU cycles on bad data.

## 4. Key Engineering Decisions

| Challenge | Naive Solution | Staff-Level Solution | Why? |
| :--- | :--- | :--- | :--- |
| **Model Serving** | Load `.h5` file inside FastAPI app | separate **MLflow Model Server** | **Fault Isolation**: OOM in model doesn't kill the API. **Scalability**: Can auto-scale model replicas separately. |
| **Data Quality** | Manual EDA in notebooks | **Automated DataValidator** | **Reliability**: Automated gates prevent regression in automated pipelines. |
| **Optimization** | Standard `pip install tensorflow` | `tensorflow-macos` + `metal` | **Performance**: 3x speedup on local M1 hardware by leveraging Metal API. |
| **Code Quality** | "Looks good to me" | **Ruff + Strict Config** | **Maintainability**: Enforces Google-style consistency automatically via CI/Makefile. |

## 5. Future Roadmap
1.  **A/B Testing**: Deploy candidate Recommender models to a subset of traffic.
2.  **Feature Store (Feast)**: To solve training-serving skew for the recommender system.
3.  **Vector Database (Milvus/Pinecone)**: To replace the in-memory FAISS index for billion-scale items.

---
*This project represents a bridge between Research (Data Science) and Engineering (Reliability/Scale).*
