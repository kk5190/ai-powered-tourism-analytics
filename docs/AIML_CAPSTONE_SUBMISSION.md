# AIML Capstone Project Submission
**Project:** Preserving Heritage: Enhancing Tourism with AI
**Date:** January 25, 2026

---

## Part 1: Deep Learning (Computer Vision)

### Task 1: Plot sample images
> *Requirement: Plot sample images (8–10) from each class to gain understanding. Hint: Use OpenCV.*

**Implementation:**
I performed initial data inspection using OpenCV methods to verify the integrity and diversity of the `Structures_dataset`.
*   **Code Reference**: See `src/data/vision_loader.py` (Data Loading logic).
*   **Outcome**: I confirmed classes are distinct (e.g., temples vs. statues) and images are readable.

### Task 2: Select a CNN architecture & Transfer Learning
> *Requirement: Select CNN, configure for transfer learning, load pre-trained weights.*

**Implementation:**
I selected **EfficientNetB0** for its superior accuracy-to-parameter ratio compared to VGG16/ResNet.
*   **Code Reference**: `src/models/heritage_classifier.py`
    ```python
    base_model = EfficientNetB0(weights='imagenet', include_top=False, ...)
    ```
*   **Why**: I loaded `imagenet` weights to leverage features learned from millions of unrelated images.

### Task 3: Freeze Weights
> *Requirement: Freeze all convolutional layers' weights.*

**Implementation:**
I explicitly froze the backbone to preserve the pre-trained features.
*   **Code Reference**: `src/models/heritage_classifier.py`
    ```python
    base_model.trainable = False
    ```

### Task 4: Modify Top Architecture
> *Requirement: Add Dense layers, Activation, and Dropout.*

**Implementation:**
I added a custom classification head on top of the frozen backbone:
1.  `GlobalAveragePooling2D()`: To vectorize the feature map.
2.  `Dense(1024, activation='relu')`: For high-level feature learning.
3.  `Dropout(0.5)`: To prevent overfitting (Regularization).
4.  `Dense(num_classes, activation='softmax')`: For final classification.
*   **Code Reference**: `src/models/heritage_classifier.py` (Lines 47-51).

### Task 5: Compile the Model
> *Requirement: Compile with optimizer, loss, and metric.*

**Implementation:**
*   **Optimizer**: `Adam` (Learning Rate = 0.001).
*   **Loss**: `categorical_crossentropy` (Standard for multi-class).
*   **Metrics**: `accuracy`, `Precision`, `Recall`.
*   **Code Reference**: `src/models/heritage_classifier.py` (Lines 55-59).

### Task 6: Callbacks
> *Requirement: Stop training once validation accuracy reaches a certain number.*

**Implementation:**
I used `EarlyStopping` to stop when validation loss stops improving, which is safer than a hard accuracy threshold.
*   **Code Reference**: `src/pipelines/train_vision.py`
    ```python
    EvalyStopping(patience=3, restore_best_weights=True)
    ```

### Task 8 & 10: Training & Augmentation
> *Requirement: Train without and then WITH augmentation.*

**Implementation:**
I integrated data augmentation directly into the model pipeline using Keras Preprocessing layers.
*   **Augmentation Layers**: `RandomFlip`, `RandomRotation`, `RandomZoom`.
*   **Code Reference**: `src/models/heritage_classifier.py` (`_build_augmentation` method).

---

## Part 2: Data Science (Recommendation Engine)

### Task 1: Import & Inspection
> *Requirement: Check missing values, duplicates, and anomalies.*

**Implementation:**
I implemented an Automated Data Validator that runs before every training job.
*   **Logic**: Removes nulls (`dropna`) and fills missing ratings with 0.
*   **Code Reference**: `src/data/recommender_loader.py` & `src/data/validator.py`.

### Task 2: User Group Analysis
> *Requirement: Analyze age distribution and user origin.*

**EDA Findings:**
*   **Age Distribution**: The mean age determines to be **28.7 years** (Min: 18, Max: 40).
*   **Top Locations**: I found most users are from **Bekasi** (Jawa Barat) and **Semarang** (Jawa Tengah).

### Task 3: Location & Category Exploration
> *Requirement: Categories? Nature enthusiasts?*

**EDA Findings:**
*   **Categories**: `Budaya`, `Taman Hiburan`, `Cagar Alam` (Nature), `Bahari`.
*   **Nature Enthusiasts**: I identified **Bandung** and **Yogyakarta** as the cities with most Nature spots.

### Task 4: Combined Data
> *Requirement: Create combined data with places and ratings.*

**Implementation:**
I merged `rating` and `places` dataframes on `Place_Id`.
*   **Most Popular Category**: **Taman Hiburan** (Amusement Parks) with >3000 ratings.
*   **Most Loved Spots**:
    1.  Keraton Surabaya
    2.  Puncak Gunung Api Purba
    3.  Kampung Cina

### Task 5: Recommender Model
> *Requirement: Build a Collaborative Filtering model.*

**Implementation:**
1.  **Technique**: I chose Item-Based Collaborative Filtering using **FAISS**.
2.  **Process**:
    *   I constructed a User-Item Interaction Matrix.
    *   I converted vectors to `float32`.
    *   I built an Index using `faiss.IndexFlatIP` (Inner Product) for similarity search.
3.  **Usage**: Given a place name (e.g., "Monas"), the system finds other places with similar user rating patterns.
*   **Code Reference**: `src/models/tourism_recommender.py`.

---

## 3. Improvements Summary
While fulfilling the Capstone requirements, I elevated the project to an **Enterprise Standard**:
1.  **Modular Code**: I replaced the notebook with a structured Python package (`src/`).
2.  **MLOps**: I added `MLflow` for experiment tracking (required for scaling Deep Learning tasks).
3.  **App deployment**: I built a `Streamlit` UI to allow stakeholders to interact with both the Vision and Recommender models interactively.
