import mlflow
import tensorflow as tf
import json
import numpy as np
import cv2
from typing import List, Dict, Any

class HeritageModelWrapper(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        """
        Loads the model and artifacts from the MLflow artifact location.
        """
        # Load Keras Model
        # output_graph_path refers to the path in the artifact dictionary
        self.model = tf.keras.models.load_model(context.artifacts["keras_model"])
        
        # Load Class Indices
        with open(context.artifacts["class_indices"], 'r') as f:
            self.class_indices = json.load(f)
            # Create reverse mapping: index -> class_name
            self.class_names = {v: k for k, v in self.class_indices.items()}
            
    def predict(self, context, model_input):
        """
        model_input: dict with key "inputs" containing list of images or numpy array
        Returns: List of dictionaries with class_name and confidence
        """
        # Handle different input formats from MLflow Serving
        if isinstance(model_input, dict) and "inputs" in model_input:
            images = np.array(model_input["inputs"])
        elif isinstance(model_input, (list, np.ndarray)):
            images = np.array(model_input)
        else:
            # Fallback for pandas DataFrame input which MLflow sometimes uses
             images = model_input.values if hasattr(model_input, 'values') else model_input

        # Preprocessing (Resize & EfficientNet Preprocess)
        # Note: We assume input is already resized if coming from API, 
        # but for robustness we could enforce it here if we accepted raw bytes.
        # For now, we assume the API sends pre-sized arrays as per contract.
        
        # Inference
        probs = self.model.predict(images)
        
        # Postprocessing
        results = []
        for i, prob_vector in enumerate(probs):
            class_idx = np.argmax(prob_vector)
            confidence = float(prob_vector[class_idx])
            class_name = self.class_names.get(class_idx, "Unknown")
            
            results.append({
                "predictions": prob_vector.tolist(), # Raw probs for debugging
                "predicted_class": class_name,
                "confidence": confidence
            })
            
        return results
