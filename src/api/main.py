from fastapi import FastAPI, UploadFile, File, HTTPException
from src.api.schemas import RecommendationRequest, RecommendationResponse, ClassificationResponse
from src.models.heritage_classifier import HeritageClassifier
from src.models.tourism_recommender import TourismRecommender
from src.data.recommender_loader import RecommenderDataLoader
from src.config import VISION_MODEL_PATH, RECOMMENDER_MODEL_PATH, IMG_SIZE
import tensorflow as tf
import numpy as np
import cv2
import json
import uvicorn
import mlflow
from contextlib import asynccontextmanager

# Set MLflow Experiment for API Traces
mlflow.set_experiment("API Tracing")

# Global variables for models
vision_model = None
recommender_model = None
places_df = None
class_indices = None
class_names = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models
    global vision_model, recommender_model, places_df, class_indices, class_names
    
    # Load Vision Model
    try:
        vision_model = HeritageClassifier(num_classes=1) # Dummy num_classes, will be overwritten by load
        vision_model.load(VISION_MODEL_PATH)
        
        with open(VISION_MODEL_PATH.parent / "class_indices.json", 'r') as f:
            class_indices = json.load(f)
            class_names = {v: k for k, v in class_indices.items()}
            
    except Exception as e:
        print(f"Warning: Could not load Vision Model: {e}")

    # Load Recommender Model
    try:
        recommender_model = TourismRecommender()
        recommender_model.load(RECOMMENDER_MODEL_PATH)
        
        loader = RecommenderDataLoader()
        _, _, places_df = loader.load_data()
        
    except Exception as e:
        print(f"Warning: Could not load Recommender Model: {e}")
        
    yield
    # Clean up

app = FastAPI(title="AI-Powered Tourism Analytics API", lifespan=lifespan)

@app.get("/")
def health_check():
    return {"status": "ok", "version": "1.0.0"}

@app.post("/predict/classify", response_model=ClassificationResponse)
@mlflow.trace(name="predict_classify")
async def classify_image(file: UploadFile = File(...)):
    if not vision_model:
        raise HTTPException(status_code=503, detail="Vision model not loaded")
        
    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
        
    # Preprocess
    with mlflow.start_span("preprocess") as span:
        image = cv2.resize(image, IMG_SIZE)
        image = tf.keras.applications.efficientnet.preprocess_input(image)
        image = np.expand_dims(image, axis=0)
    
    # Predict
    with mlflow.start_span("inference") as span:
        preds = vision_model.predict(image)
        class_idx = np.argmax(preds[0])
        confidence = float(preds[0][class_idx])
    
    return {
        "predicted_class": class_names.get(class_idx, "Unknown"),
        "confidence": confidence
    }

@app.post("/predict/recommend", response_model=RecommendationResponse)
@mlflow.trace(name="predict_recommend")
def recommend_places(request: RecommendationRequest):
    if not recommender_model:
        raise HTTPException(status_code=503, detail="Recommender model not loaded")
        
    recommendations, error = recommender_model.recommend(
        request.place_name, 
        places_df, 
        top_n=request.top_n
    )
    
    if error:
        raise HTTPException(status_code=404, detail=error)
        
    return {"recommendations": recommendations.to_dict(orient="records")}
