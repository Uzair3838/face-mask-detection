from flask import Flask, request, render_template
import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename

app = Flask(__name__, template_folder=os.path.join(os.path.dirname(__file__), 'templates'))

# --- Config ---
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

IMG_SIZE = 100

# --- Load trained model (trained locally, same environment — no version mismatch) ---
model = load_model('model/mask_detector.keras')

# --- Load OpenCV's pretrained face detector ---
# This is NOT our model - it's a classic algorithm just to find WHERE the face is
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# --- Class labels (must match training order — alphabetical from LabelEncoder) ---
class_labels = ['with_mask', 'without_mask']


def predict_mask(image_path):
    """
    Takes an image path, detects face(s), runs our model on each face,
    returns list of results with bounding boxes and predictions.
    """
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces - returns list of (x, y, width, height)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    results = []

    for (x, y, w, h) in faces:
        # Crop the face region
        face_img = img[y:y+h, x:x+w]

        # Resize and normalize - same preprocessing as training
        face_resized = cv2.resize(face_img, (IMG_SIZE, IMG_SIZE))
        face_normalized = face_resized.astype('float32') / 255.0
        face_input = np.expand_dims(face_normalized, axis=0)  # add batch dimension

        # Predict
        prediction = model.predict(face_input, verbose=0)[0]
        predicted_class = np.argmax(prediction)
        confidence = round(float(prediction[predicted_class]) * 100, 2)
        label = class_labels[predicted_class]

        # Draw rectangle and label on the image
        color = (0, 255, 0) if label == 'with_mask' else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
        cv2.putText(img, f"{label} ({confidence}%)", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        results.append({'label': label, 'confidence': confidence})

    # Save the annotated image
    output_path = image_path.replace('.', '_result.')
    cv2.imwrite(output_path, img)

    return results, output_path


@app.route('/')
def home():
    return render_template('index.html', results=None)


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return render_template('index.html', error="No image uploaded.")

    file = request.files['image']
    if file.filename == '':
        return render_template('index.html', error="No file selected.")

    # Save uploaded file
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # Run prediction
    results, output_path = predict_mask(filepath)

    if len(results) == 0:
        return render_template('index.html', error="No face detected. Try another image.")

    return render_template(
        'index.html',
        results=results,
        original_image=filepath,
        result_image=output_path
    )


if __name__ == '__main__':
    app.run(debug=True)