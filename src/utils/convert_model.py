
import mlflow
import mlflow.pyfunc
from mlflow.models.signature import infer_signature
import tensorflow as tf
import numpy as np
import base64
import cv2
from pathlib import Path
import shutil
import pandas as pd
import json

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT_DIR / "models"
H5_PATH = MODELS_DIR / "heritage_classifier.h5"
ARTIFACT_PATH = MODELS_DIR / "heritage_classifier"
# Optional: Load class names if you have them in a file. 
# For now, we'll map index to string prediction or just return index.
# In a real scenario, we'd bundle class_indices.json as an artifact.

class HeritageModelWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        """
        Load the model from the artifacts.
        """
        keras_model_path = context.artifacts["keras_model"]
        print(f"Loading Keras model from {keras_model_path}...")
        self.model = tf.keras.models.load_model(keras_model_path, compile=False)
        print("Model loaded successfully.")

    def predict(self, context, model_input):
        """
        Predict method matching MLflow PyFunc signature.
        model_input: pandas.DataFrame with an 'inputs' column containing Base64 strings.
        """
        # Extract the base64 string from the input DataFrame
        # FastAPI sends: {"inputs": ["base64string"]} -> MLflow converts to DataFrame
        
        # Handle different input shapes/types just in case
        if isinstance(model_input, pd.DataFrame):
            # Take the first row's 'inputs' column
            input_b64 = model_input["inputs"].iloc[0] 
        elif isinstance(model_input, dict):
             input_b64 = model_input["inputs"][0]
        else:
            raise ValueError(f"Unsupported input type: {type(model_input)}")

        # Decode Base64 to Image
        try:
            image_data = base64.b64decode(input_b64)
            np_arr = np.frombuffer(image_data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            raise ValueError(f"Failed to decode base64 image: {e}")

        if img is None:
            raise ValueError("Decoded image is None. Check input base64 string.")

        # Preprocessing (Resize to 224x224, Convert BGR to RGB)
        img = cv2.resize(img, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Expand dims to (1, 224, 224, 3)
        img_batch = np.expand_dims(img, axis=0)

        # Predict
        preds = self.model.predict(img_batch)
        
        # Post-processing
        # preds is shape (1, num_classes)
        predicted_idx = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))

        # Return result
        # We return a list of dicts or a DataFrame to match PyFunc expectations
        return [{"predicted_class": str(predicted_idx), "confidence": confidence}]

def convert_model():
    print(f"Preparing to wrap model from {H5_PATH}...")
    if not H5_PATH.exists():
        print(f"Error: {H5_PATH} does not exist.")
        return

    # Clean up existing artifact
    if ARTIFACT_PATH.exists():
        print(f"Removing existing artifact at {ARTIFACT_PATH}...")
        shutil.rmtree(ARTIFACT_PATH)

    # Define artifacts to bundle
    artifacts = {
        "keras_model": str(H5_PATH)
    }

    # Save as PyFunc model
    print(f"Saving MLflow PyFunc model to {ARTIFACT_PATH}...")
    mlflow.pyfunc.save_model(
        path=str(ARTIFACT_PATH),
        python_model=HeritageModelWrapper(),
        artifacts=artifacts,
        # We can specify conda_env or pip_requirements to ensure the server has dependencies
        pip_requirements=[
            "tensorflow",
            "numpy",
            "opencv-python-headless", 
            "pandas"
        ]
    )
    print("Conversion complete!")

if __name__ == "__main__":
    convert_model()
