# AI-Powered Tourism Analytics & Heritage Preservation

## Overview

This project applies Machine Learning and Deep Learning to solve two real-world tourism problems:
- Monitoring historical structures using image classification to support maintenance and preservation.
- Recommending tourist destinations using user behavior and ratings to improve personalized travel experiences.

The solution combines Computer Vision, Exploratory Data Analysis, and Recommendation Systems into a single, end-to-end ML workflow.

## Problem Statement

Governments and tourism agencies manage centuries-old heritage structures that require regular monitoring and maintenance. At the same time, understanding tourist preferences is critical for effective promotion and engagement.
This project addresses both challenges by:
- Automatically classifying historical structures from images.
- Recommending tourist destinations based on user demographics and historical ratings.

## Getting Started

This project has been refactored from a Jupyter Notebook into a command-line application. Follow the instructions below to set it up and run it.

### Prerequisites

- Python 3.7+
- pip

### Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```

2.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: A `requirements.txt` file will be generated in a subsequent step.)*

### Directory Structure

-   `ml_app/`: The main application directory.
    -   `src/`: Contains the core source code for the application.
    -   `data/`: Intended for data files (e.g., CSVs, images).
    -   `models/`: Intended for trained model files.
    -   `main.py`: The command-line interface for the application.

### Usage

The application has two main commands: `classify` and `recommend`.

#### Image Classification

To classify an image of a historical structure, use the `classify` command:

```bash
python ml_app/main.py classify <path-to-your-image>
```

**Example:**

```bash
python ml_app/main.py classify ml_app/data/dummy_image.png
```

To use your own trained model, you can provide the path to the model file with the `--model_path` argument:

```bash
python ml_app/main.py classify <path-to-your-image> --model_path ml_app/models/your_model.h5
```

#### Tourism Recommendation

To get tourism recommendations, use the `recommend` command and provide the name of a tourist place:

```bash
python ml_app/main.py recommend "<place-name>"
```

**Example:**

```bash
python ml_app/main.py recommend "Place A"
```

You can also specify the path to your tourism data CSV file with the `--data_path` argument:

```bash
python ml_app/main.py recommend "Place A" --data_path ml_app/data/your_tourism_data.csv
```

### Adding Your Data and Models

This application is set up to work with your own data and models.

-   **Data:** Place your tourism data CSV file and any images you want to classify in the `ml_app/data/` directory.
-   **Models:** Place your trained `.h5` model file in the `ml_app/models/` directory.

Remember to update the file paths in the commands accordingly.

## Project Architecture
### Part 1: Computer Vision – Historical Structure Classification
- Image classification using Convolutional Neural Networks (CNNs).
- Applied transfer learning with a pre-trained CNN backbone.
- Fine-tuned dense layers with dropout regularization.
- Monitored validation accuracy and controlled overfitting using callbacks.
Categories include: altar, dome, bell tower, stained glass, vault, gargoyle, flying buttress, etc.

### Part 2: Recommendation System – Tourism Personalization
- Performed EDA on user demographics, locations, tourist attractions, and ratings.
- Analyzed tourism preferences across cities, age groups, and categories.
- Built a collaborative filtering–based recommendation engine using user–place interactions.
- Generated personalized place recommendations based on historical ratings.

## Tech Stack

- Languages: Python
- ML / DL: TensorFlow, Keras, scikit-learn
- Data Analysis: pandas, NumPy
- Computer Vision: OpenCV
- Visualization: Matplotlib, Seaborn
- Environment: Google Colab

## Key Skills Demonstrated

- End-to-end ML lifecycle (data → modeling → evaluation)
- Transfer learning with CNNs
- Recommendation systems & collaborative filtering
- Feature engineering & exploratory data analysis
- Model regularization and performance monitoring
- Business-driven ML problem solving
