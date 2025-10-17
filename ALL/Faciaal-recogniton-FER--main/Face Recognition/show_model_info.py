#!/usr/bin/env python3
"""
Show ML Model Information and Setup
"""

import os
import sys

def check_model_files():
    """Check for model files"""
    print("=" * 70)
    print("ML MODEL INFORMATION")
    print("=" * 70)
    
    # Check model files
    model_path = 'emotion_model.h5'
    encoder_path = 'label_encoder.pkl'
    
    print("\n[1] Model Files:")
    if os.path.exists(model_path):
        size = os.path.getsize(model_path) / (1024 * 1024)  # Convert to MB
        print(f"  [OK] {model_path} ({size:.2f} MB)")
    else:
        print(f"  [NOT FOUND] {model_path}")
    
    if os.path.exists(encoder_path):
        size = os.path.getsize(encoder_path) / 1024  # Convert to KB
        print(f"  [OK] {encoder_path} ({size:.2f} KB)")
    else:
        print(f"  [NOT FOUND] {encoder_path}")
    
    # Check dependencies
    print("\n[2] Dependencies:")
    try:
        import tensorflow as tf
        print(f"  [OK] TensorFlow: {tf.__version__}")
    except ImportError:
        print("  [NOT FOUND] TensorFlow")
    
    try:
        import cv2
        print(f"  [OK] OpenCV: {cv2.__version__}")
    except ImportError:
        print("  [NOT FOUND] OpenCV")
    
    try:
        import numpy as np
        print(f"  [OK] NumPy: {np.__version__}")
    except ImportError:
        print("  [NOT FOUND] NumPy")
    
    try:
        from sklearn import __version__
        print(f"  [OK] Scikit-learn: {__version__}")
    except ImportError:
        print("  [NOT FOUND] Scikit-learn")
    
    # Check training data
    print("\n[3] Training Data:")
    data_dir = 'emotion_data'
    if os.path.exists(data_dir):
        print(f"  [OK] Training data directory found")
        
        emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        total_images = 0
        
        for emotion in emotions:
            emotion_dir = os.path.join(data_dir, emotion)
            if os.path.exists(emotion_dir):
                count = len([f for f in os.listdir(emotion_dir) 
                           if f.endswith(('.jpg', '.jpeg', '.png'))])
                total_images += count
                print(f"    {emotion}: {count} images")
            else:
                print(f"    {emotion}: 0 images (directory not found)")
        
        print(f"  Total training images: {total_images}")
    else:
        print(f"  [NOT FOUND] Training data directory")
    
    # Model Architecture Info
    print("\n[4] Model Architecture:")
    print("  Architecture: Convolutional Neural Network (CNN)")
    print("  Input Size: 48x48 grayscale images")
    print("  Number of Classes: 7 emotions")
    print("  Framework: TensorFlow/Keras")
    print("  Layers:")
    print("    - 3 Convolutional blocks (32, 64, 128 filters)")
    print("    - MaxPooling and Dropout layers")
    print("    - 2 Dense layers (512, 256 neurons)")
    print("    - Output layer with softmax activation")
    
    # Emotion Classes
    print("\n[5] Emotion Classes:")
    emotions_info = [
        "Angry - Red square",
        "Disgust - Dark Green square",
        "Fear - Purple square",
        "Happy - Green square",
        "Sad - Red square",
        "Surprise - Orange square",
        "Neutral - Cyan square"
    ]
    for emotion in emotions_info:
        print(f"  * {emotion}")
    
    # Load and show model details
    if os.path.exists(model_path):
        print("\n[6] Loading Model Details:")
        try:
            import tensorflow as tf
            from tensorflow.keras.models import load_model
            
            model = load_model(model_path)
            print(f"  [OK] Model loaded successfully")
            print(f"  Total parameters: {model.count_params():,}")
            
            # Model summary
            print("\n[7] Model Summary:")
            model.summary()
            
        except Exception as e:
            print(f"  [ERROR] Could not load model: {e}")
    
    print("\n" + "=" * 70)
    print("Available Scripts:")
    print("  1. run_ml_detector.py     - Run ML emotion detection with camera")
    print("  2. ml_data_collector.py   - Collect training data")
    print("  3. ml_model_trainer.py    - Train the CNN model")
    print("=" * 70)

if __name__ == "__main__":
    check_model_files()
