import mlflow
import tensorflow as tf
from src.data.vision_loader import VisionDataLoader
from src.models.heritage_classifier import HeritageClassifier
from src.config import VISION_MODEL_PATH, EPOCHS, BATCH_SIZE
import json
import os

class MLflowCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs:
            mlflow.log_metrics(logs, step=epoch)

def main():
    print("Starting Vision Model Training...")
    mlflow.set_experiment("Heritage Classification")
    
    # Enable Auto-Logging (Best Practice: Captures params, metrics, model summary automatically)
    mlflow.tensorflow.autolog(log_models=False) # We log model manually to control registration naming
    
    with mlflow.start_run():
        # Load Data
        loader = VisionDataLoader()
        train_ds, val_ds = loader.load_data()
        class_names = loader.get_class_names()
        mlflow.log_param("custom_num_classes", len(class_names)) # specific custom param
        
        print(f"Classes found: {class_names}")
        
        # Build Model
        classifier = HeritageClassifier(num_classes=len(class_names))
        
        # Train
        # Autolog will capture metrics automatically now
        history = classifier.train(
            train_ds, 
            val_ds, 
            epochs=EPOCHS,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
            ]
        )
        
        # Save Model to local path for API usage
        classifier.save(VISION_MODEL_PATH)
        mlflow.log_artifact(str(VISION_MODEL_PATH))
        
        # Log properly as an MLflow Model (enables versioning)
        # BEST PRACTICE: Add Signature (Input/Output Schema)
        from mlflow.models import infer_signature
        
        # Create a sample input for signature
        sample_batch = next(iter(train_ds.take(1)))
        sample_input = sample_batch[0].numpy()
        sample_prediction = classifier.model.predict(sample_input)
        signature = infer_signature(sample_input, sample_prediction)
        
        mlflow.keras.log_model(
            classifier.model,
            artifact_path="model",
            registered_model_name="HeritageClassifier_EfficientNetB0",
            signature=signature
        )
        
        # Save Class Names
        class_indices = {name: i for i, name in enumerate(class_names)}
        with open(VISION_MODEL_PATH.parent / "class_indices.json", 'w') as f:
            json.dump(class_indices, f)
        mlflow.log_artifact(str(VISION_MODEL_PATH.parent / "class_indices.json"))
            
    print("Training finished.")

if __name__ == "__main__":
    main()
