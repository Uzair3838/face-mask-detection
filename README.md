# Face Mask Detection

A computer vision app that detects faces in an image and classifies each one as wearing a mask or not, using a custom-trained CNN.

## Overview

Trained a Convolutional Neural Network from scratch on 7,553 images (with_mask / without_mask). Used OpenCV's Haar Cascade for face detection and the CNN for mask classification. Achieved **96.10% validation accuracy**.

## Tech Stack

- Python
- TensorFlow / Keras (CNN)
- OpenCV (face detection)
- Flask
- HTML/CSS

## Project Structure

    face-mask-detector/
    ├── app.py                  # Flask web app
    ├── model/
    │   └── mask_detector.h5    # Trained CNN model
    ├── templates/
    │   └── index.html          # Frontend UI
    ├── static/
    │   └── uploads/             # Uploaded & result images
    ├── assets/                  # Training visualizations
    │   ├── training_history.png
    │   ├── confusion_matrix.png
    │   └── sample_predictions.png
    └── requirements.txt

## How to Run

1. Install dependencies:

        pip install -r requirements.txt

2. Run the app:

        python app.py

3. Open browser:

        http://127.0.0.1:5000

4. Upload an image with a visible face and click Detect Mask

## Model Training

Model was trained locally using TensorFlow 2.21 / Keras 3.15. Training pipeline:

1. Loaded and resized 7,553 images to 100x100
2. Built a 3-layer CNN (Conv2D + MaxPooling blocks)
3. Trained for 15 epochs with Adam optimizer
4. Evaluated on a 20% held-out test set

## Results


| Metric | Score |
|--------|-------|
| Test Accuracy | 96.43% |
| Precision (with_mask) | 96% |
| Precision (without_mask) | 97% |
| Recall (with_mask) | 97% |
| Recall (without_mask) | 96% |

### Training History

![Training History](assets/training_history.png)

### Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.png)

### Sample Predictions

![Sample Predictions](assets/sample_predictions.png)

## Dataset

[Face Mask Detection Dataset](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset)

> Note: Face detection uses OpenCV's Haar Cascade. The CNN only classifies already-detected face crops.