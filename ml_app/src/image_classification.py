import tensorflow as tf
import numpy as np

# TODO: Replace with the actual class names from your dataset.
CLASS_NAMES = ['altar', 'apse', 'bell_tower', 'column', 'dome(inner)', 'dome(outer)', 'flying_buttress', 'gargoyle', 'stained_glass', 'vault']

def load_classification_model(model_path=None):
    """
    Loads the image classification model.
    If a model_path is provided, it attempts to load the model from that path.
    Otherwise, it creates a simple dummy model for demonstration purposes.
    """
    if model_path:
        try:
            # NOTE: The following line is commented out.
            # When you have your actual model, you can uncomment this line.
            # model = tf.keras.models.load_model(model_path)

            # For now, we'll inform the user and return a dummy model.
            print(f"INFO: Model path '{model_path}' provided, but we are using a dummy model for now.")
            print("INFO: To load your actual model, uncomment the corresponding line in 'load_classification_model'.")
            model = create_dummy_model()
            return model
        except Exception as e:
            print(f"Error loading model from {model_path}: {e}")
            print("Creating a dummy model instead.")
            return create_dummy_model()
    else:
        print("No model path provided. Creating a dummy model for demonstration.")
        return create_dummy_model()

def create_dummy_model():
    """
    Creates a simple dummy Keras model.
    This model has the correct output shape but is not trained.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(len(CLASS_NAMES), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def predict_image_class(model, image_array):
    """
    Predicts the class of an image using the provided model.
    For the dummy model, it returns a random class.
    """
    # The following lines would be used with a real, trained model.
    # predictions = model.predict(image_array)
    # predicted_class_index = np.argmax(predictions[0])
    # predicted_class_name = CLASS_NAMES[predicted_class_index]

    # For demonstration, we'll return a random class.
    print("INFO: Using the dummy model to return a random prediction.")
    predicted_class_name = np.random.choice(CLASS_NAMES)

    return predicted_class_name
