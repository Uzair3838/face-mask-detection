import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

print("=" * 60)
print("STEP 1: Loading images from dataset folders")
print("=" * 60)

IMG_SIZE = 100
dataset_path = 'data'
categories = ['with_mask', 'without_mask']

data = []
labels = []

for category in categories:
    folder_path = os.path.join(dataset_path, category)
    count = 0
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        try:
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            data.append(img)
            labels.append(category)
            count += 1
        except:
            pass
    print(f"  Loaded {count} images from '{category}'")

print(f"\nTotal images loaded: {len(data)}")

print("\n" + "=" * 60)
print("STEP 2: Preprocessing (normalizing + encoding labels)")
print("=" * 60)

# FIX: use float32 instead of default float64 — cuts memory usage in half
data = np.array(data, dtype=np.float32) / 255.0
labels = np.array(labels)

le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_categorical = to_categorical(labels_encoded)

print(f"Data shape: {data.shape}")
print(f"Classes found: {le.classes_}")

print("\n" + "=" * 60)
print("STEP 3: Splitting into train/test sets (80/20)")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    data, labels_categorical, test_size=0.2, random_state=42
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

print("\n" + "=" * 60)
print("STEP 4: Building CNN architecture")
print("=" * 60)

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
print("Model built successfully. Architecture summary:\n")
model.summary()

print("\n" + "=" * 60)
print("STEP 5: Training model (this will take time on CPU — be patient)")
print("=" * 60 + "\n")

history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_test, y_test)
)

print("\n" + "=" * 60)
print("STEP 6: Evaluating on test set")
print("=" * 60)

loss, accuracy = model.evaluate(X_test, y_test)
print(f"\nFinal Test Accuracy: {accuracy * 100:.2f}%")
print(f"Final Test Loss: {loss:.4f}")

print("\n" + "=" * 60)
print("STEP 7: Generating training history graph")
print("=" * 60)

os.makedirs('assets', exist_ok=True)

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy', color='#2ecc71', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='#3498db', linewidth=2)
plt.title('Model Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss', color='#e74c3c', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss', color='#f39c12', linewidth=2)
plt.title('Model Loss', fontsize=14, fontweight='bold')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend(loc='upper right')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('assets/training_history.png', dpi=150)
plt.close()
print("Saved: assets/training_history.png")

print("\n" + "=" * 60)
print("STEP 8: Generating confusion matrix")
print("=" * 60)

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true_classes = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true_classes, y_pred_classes)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_,
            cbar=True, linewidths=1, linecolor='white')
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.savefig('assets/confusion_matrix.png', dpi=150)
plt.close()
print("Saved: assets/confusion_matrix.png")

print("\n" + "=" * 60)
print("STEP 9: Classification report")
print("=" * 60 + "\n")

print(classification_report(y_true_classes, y_pred_classes, target_names=le.classes_))

print("=" * 60)
print("STEP 10: Generating sample predictions grid")
print("=" * 60)

plt.figure(figsize=(12, 12))
indices = np.random.choice(len(X_test), 9, replace=False)

for i, idx in enumerate(indices):
    plt.subplot(3, 3, i+1)
    plt.imshow(cv2.cvtColor((X_test[idx] * 255).astype('uint8'), cv2.COLOR_BGR2RGB))

    true_label = le.classes_[y_true_classes[idx]]
    pred_label = le.classes_[y_pred_classes[idx]]
    confidence = y_pred[idx][y_pred_classes[idx]] * 100

    color = 'green' if true_label == pred_label else 'red'
    plt.title(f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
              color=color, fontsize=10, fontweight='bold')
    plt.axis('off')

plt.tight_layout()
plt.savefig('assets/sample_predictions.png', dpi=150)
plt.close()
print("Saved: assets/sample_predictions.png")

print("\n" + "=" * 60)
print("STEP 11: Saving trained model")
print("=" * 60)

os.makedirs('model', exist_ok=True)

# Save in modern .keras format (matches Keras 3.x, recommended going forward)
model.save('model/mask_detector.keras')

# Keep weights-only as a backup too
model.save_weights('model/mask_detector.weights.h5')

print("Saved: model/mask_detector.keras")
print("Saved: model/mask_detector.weights.h5")

print("\n" + "=" * 60)
print("ALL DONE! Training complete.")
print("=" * 60)