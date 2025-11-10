"""
Model Evaluation Script
Evaluates the trained model on test data and provides detailed metrics
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import json

# Configuration
MODEL_PATH = "action_recognition_model.keras"
TEST_DIR = "Structured/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load model (try .keras first, then .h5 as fallback)
print(f"Loading model from {MODEL_PATH}...")
if os.path.exists(MODEL_PATH):
    model = keras.models.load_model(MODEL_PATH)
elif os.path.exists("action_recognition_model.h5"):
    print("Using action_recognition_model.h5 instead...")
    model = keras.models.load_model("action_recognition_model.h5")
else:
    raise FileNotFoundError(f"Model file not found. Expected {MODEL_PATH} or action_recognition_model.h5")

# Load class names
with open('class_names.json', 'r') as f:
    class_names = json.load(f)

print(f"Loaded model with {len(class_names)} classes: {class_names}")

# Create test data generator
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False,
    seed=42
)

# Evaluate model
print("\nEvaluating model...")
test_loss, test_accuracy, test_top3 = model.evaluate(test_generator, verbose=1)
print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Test Top-3 Accuracy: {test_top3:.4f} ({test_top3*100:.2f}%)")

# Generate predictions
print("\nGenerating predictions...")
test_generator.reset()
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = test_generator.classes

# Per-class accuracy
print("\nPer-class Accuracy:")
class_correct = np.zeros(len(class_names))
class_total = np.zeros(len(class_names))

for i in range(len(true_classes)):
    class_total[true_classes[i]] += 1
    if predicted_classes[i] == true_classes[i]:
        class_correct[true_classes[i]] += 1

for i, class_name in enumerate(class_names):
    accuracy = class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    print(f"{class_name:20s}: {accuracy:.4f} ({accuracy*100:.2f}%) - {int(class_correct[i])}/{int(class_total[i])}")

# Classification report
print("\n" + "="*80)
print("Detailed Classification Report:")
print("="*80)
print(classification_report(
    true_classes,
    predicted_classes,
    target_names=class_names,
    digits=4
))

# Confusion matrix
cm = confusion_matrix(true_classes, predicted_classes)
plt.figure(figsize=(14, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - Human Action Recognition', fontsize=16, pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_evaluation.png', dpi=300, bbox_inches='tight')
print("\nConfusion matrix saved as 'confusion_matrix_evaluation.png'")

# Normalized confusion matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(14, 12))
sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Normalized Count'})
plt.title('Normalized Confusion Matrix - Human Action Recognition', fontsize=16, pad=20)
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix_normalized.png', dpi=300, bbox_inches='tight')
print("Normalized confusion matrix saved as 'confusion_matrix_normalized.png'")

print("\nEvaluation completed!")

