"""
Inference Script for Human Action Recognition
Predicts action class from a single image or directory of images
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import json
import argparse

# Configuration
MODEL_PATH = "action_recognition_model.keras"
IMG_SIZE = (224, 224)

def load_model_and_classes():
    """Load the trained model and class names"""
    print(f"Loading model from {MODEL_PATH}...")
    if os.path.exists(MODEL_PATH):
        model = keras.models.load_model(MODEL_PATH)
    elif os.path.exists("action_recognition_model.h5"):
        print("Using action_recognition_model.h5 instead...")
        model = keras.models.load_model("action_recognition_model.h5")
    else:
        raise FileNotFoundError(f"Model file not found. Expected {MODEL_PATH} or action_recognition_model.h5")
    
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    
    print(f"Model loaded successfully with {len(class_names)} classes")
    return model, class_names

def preprocess_image(img_path):
    """Preprocess image for prediction"""
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    return img_array

def predict_image(model, class_names, img_path, top_k=3):
    """Predict action class for a single image"""
    img_array = preprocess_image(img_path)
    
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    
    # Get top-k predictions
    top_k_indices = np.argsort(predictions[0])[-top_k:][::-1]
    top_k_predictions = [(class_names[idx], predictions[0][idx]) 
                        for idx in top_k_indices]
    
    return predicted_class_idx, confidence, top_k_predictions

def main():
    parser = argparse.ArgumentParser(description='Predict human action from image(s)')
    parser.add_argument('input', type=str, 
                       help='Path to image file or directory containing images')
    parser.add_argument('--top-k', type=int, default=3,
                       help='Number of top predictions to show (default: 3)')
    
    args = parser.parse_args()
    
    # Load model
    model, class_names = load_model_and_classes()
    
    # Check if input is file or directory
    if os.path.isfile(args.input):
        # Single image prediction
        print(f"\nPredicting action for: {args.input}")
        predicted_idx, confidence, top_k_preds = predict_image(
            model, class_names, args.input, args.top_k
        )
        
        print(f"\nPredicted Action: {class_names[predicted_idx]}")
        print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
        print(f"\nTop-{args.top_k} Predictions:")
        for i, (action, conf) in enumerate(top_k_preds, 1):
            print(f"  {i}. {action}: {conf:.4f} ({conf*100:.2f}%)")
    
    elif os.path.isdir(args.input):
        # Directory of images
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        image_files = [f for f in os.listdir(args.input) 
                      if f.lower().endswith(image_extensions)]
        
        if not image_files:
            print(f"No image files found in {args.input}")
            return
        
        print(f"\nProcessing {len(image_files)} images from {args.input}...")
        print("="*80)
        
        correct = 0
        total = 0
        
        for img_file in sorted(image_files):
            img_path = os.path.join(args.input, img_file)
            predicted_idx, confidence, top_k_preds = predict_image(
                model, class_names, img_path, args.top_k
            )
            
            print(f"\n{img_file}:")
            print(f"  Predicted: {class_names[predicted_idx]} ({confidence*100:.2f}%)")
            print(f"  Top-{args.top_k}: {', '.join([f'{a}({c*100:.1f}%)' for a, c in top_k_preds])}")
        
        print("\n" + "="*80)
        print(f"Processed {len(image_files)} images")
    
    else:
        print(f"Error: {args.input} is not a valid file or directory")
        sys.exit(1)

if __name__ == "__main__":
    main()

