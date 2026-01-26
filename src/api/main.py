from fastapi import FastAPI, UploadFile, File, HTTPException
from src.api.schemas import RecommendationRequest, RecommendationResponse, ClassificationResponse
from src.models.heritage_classifier import HeritageClassifier
from src.models.tourism_recommender import TourismRecommender
from src.data.recommender_loader import RecommenderDataLoader

import tensorflow as tf
import numpy as np
import cv2
import json
import uvicorn
import mlflow
import requests
import json
from contextlib import asynccontextmanager
from src.settings import settings

# Set MLflow Experiment for API Traces
mlflow.set_experiment("API Tracing")

# Global variables for models
# Vision model (HeritageClassifier) is now decoupled and served via MLflow
recommender_model = None
places_df = None
class_indices = None
class_names = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models
    global recommender_model, places_df, class_indices, class_names
    
    # Load Vision Model Metadata (Class Names) - REMOVED
    # The PyFunc Model Server now handles class mapping internally.
    # We no longer need to read class_indices.json here.


    # Load Recommender Model
    try:
        recommender_model = TourismRecommender()
        recommender_model.load(settings.RECOMMENDER_MODEL_PATH)
        
        loader = RecommenderDataLoader()
        _, _, places_df = loader.load_data()
        
    except Exception as e:
        print(f"Warning: Could not load Recommender Model: {e}")
        
    yield
    # Clean up

app = FastAPI(title="AI-Powered Tourism Analytics API", lifespan=lifespan)

# Enable CORS for Next.js (localhost:3000)
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def health_check():
    return {"status": "ok", "version": "1.0.0"}

@app.post("/predict/classify", response_model=ClassificationResponse)
@mlflow.trace(name="predict_classify")
async def classify_image(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
        
    # Preprocess
    with mlflow.start_span("preprocess") as span:
        image = cv2.resize(image, settings.IMG_SIZE)
        image = tf.keras.applications.efficientnet.preprocess_input(image)
        # MLflow model server expects format: {"instances": [image_array]} or {"inputs": ...}
        # The image is (224, 224, 3) -> needs to be list
        payload = {"inputs": np.expand_dims(image, axis=0).tolist()}
    
    # Predict via External Model Server
    with mlflow.start_span("inference_http") as span:
        try:
            response = requests.post(settings.MODEL_SERVING_URL, json=payload)
            response.raise_for_status()
            # PyFunc returns: [{"predicted_class": "Temple", "confidence": 0.99, ...}]
            results = response.json() 
            # MLflow serving might wrap it in 'predictions' depending on version/format
            if 'predictions' in results:
                preds = results['predictions']
            else:
                preds = results
                
            first_pred = preds[0]
            
            # Safely handle if PyFunc returns the dict directly or different structure
            # Our HeritageModelWrapper returns dict with keys: 'predicted_class', 'confidence'
            predicted_class = first_pred.get('predicted_class', 'Unknown')
            confidence = first_pred.get('confidence', 0.0)

        except requests.exceptions.RequestException as e:
             raise HTTPException(status_code=503, detail=f"Model Serving unavailable: {e}")
    
    return {
        "predicted_class": predicted_class,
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
