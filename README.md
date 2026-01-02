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
