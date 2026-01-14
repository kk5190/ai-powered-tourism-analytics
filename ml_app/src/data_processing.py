import pandas as pd
from PIL import Image
import numpy as np

def load_tourism_data(filepath):
    """
    Loads tourism data from a CSV file.

    Args:
        filepath (str): The path to the CSV file.

    Returns:
        pandas.DataFrame: The loaded data.
    """
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        print(f"Error: The file '{filepath}' was not found.")
        return None

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Loads and preprocesses an image for the classification model.

    Args:
        image_path (str): The path to the image file.
        target_size (tuple): The target size for the image.

    Returns:
        numpy.ndarray: The preprocessed image.
    """
    try:
        img = Image.open(image_path)
        img = img.resize(target_size)
        img_array = np.asarray(img)
        img_array = img_array / 255.0  # Normalize to [0, 1]
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array
    except FileNotFoundError:
        print(f"Error: The file '{image_path}' was not found.")
        return None
