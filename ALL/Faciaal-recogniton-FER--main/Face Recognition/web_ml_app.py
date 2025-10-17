#!/usr/bin/env python3
"""
Web-based ML Emotion Detection Application
Flask web server with camera interface
"""

from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder
import os
import pickle
import base64
from datetime import datetime
import json

app = Flask(__name__)

class WebMLDetector:
    def __init__(self):
        self.face_cascade = None
        self.model = None
        self.label_encoder = None
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.emotion_colors = {
            'Angry': (0, 0, 255),
            'Disgust': (0, 100, 0),
            'Fear': (128, 0, 128),
            'Happy': (0, 255, 0),
            'Sad': (255, 0, 0),
            'Surprise': (0, 165, 255),
            'Neutral': (255, 255, 0)
        }
        self.img_size = 48
        self.num_classes = 7
        self.camera = None
        self.is_running = False
        
        self.load_face_cascade()
        self.load_or_create_model()
    
    def load_face_cascade(self):
        """Load face detection cascade"""
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            print("[OK] Face cascade loaded")
        except Exception as e:
            print(f"[ERROR] Loading face cascade: {e}")
    
    def load_or_create_model(self):
        """Load existing model or create new one"""
        model_path = 'emotion_model.h5'
        encoder_path = 'label_encoder.pkl'
        
        if os.path.exists(model_path) and os.path.exists(encoder_path):
            try:
                self.model = load_model(model_path)
                with open(encoder_path, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                print("[OK] Model loaded successfully")
            except Exception as e:
                print(f"[ERROR] Loading model: {e}")
                self.create_default_encoder()
        else:
            print("[WARN] No model found")
            self.create_default_encoder()
    
    def create_default_encoder(self):
        """Create default label encoder"""
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.emotion_labels)
    
    def preprocess_face(self, face_roi):
        """Preprocess face for model input"""
        try:
            face_resized = cv2.resize(face_roi, (self.img_size, self.img_size))
            face_normalized = face_resized.astype('float32') / 255.0
            face_reshaped = face_normalized.reshape(1, self.img_size, self.img_size, 1)
            return face_reshaped
        except Exception as e:
            print(f"[ERROR] Preprocessing: {e}")
            return None
    
    def predict_emotion(self, face_roi):
        """Predict emotion using ML model"""
        try:
            if self.model is None:
                return 'Neutral', 0.5
            
            processed_face = self.preprocess_face(face_roi)
            if processed_face is None:
                return 'Neutral', 0.5
            
            predictions = self.model.predict(processed_face, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][emotion_idx])
            emotion = self.label_encoder.inverse_transform([emotion_idx])[0]
            
            return emotion, confidence
        except Exception as e:
            print(f"[ERROR] Prediction: {e}")
            return 'Neutral', 0.5
    
    def start_camera(self):
        """Start camera capture"""
        if self.camera is None:
            self.camera = cv2.VideoCapture(0)
            if self.camera.isOpened():
                self.is_running = True
                print("[OK] Camera started")
                return True
        return False
    
    def stop_camera(self):
        """Stop camera capture"""
        if self.camera is not None:
            self.camera.release()
            self.camera = None
            self.is_running = False
            print("[OK] Camera stopped")
            return True
        return False
    
    def get_frame(self):
        """Get processed frame from camera"""
        if self.camera is None or not self.is_running:
            return None
        
        ret, frame = self.camera.read()
        if not ret:
            return None
        
        # Resize frame
        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        # Process each face
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            emotion, confidence = self.predict_emotion(face_roi)
            
            # Get color
            color = self.emotion_colors.get(emotion, (255, 255, 255))
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Draw label
            label = f"{emotion} ({confidence:.0%})"
            cv2.putText(frame, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def capture_and_analyze(self):
        """Capture frame and analyze emotions"""
        if self.camera is None or not self.is_running:
            return None
        
        ret, frame = self.camera.read()
        if not ret:
            return None
        
        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )
        
        results = {
            'faces': [],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        # Process each face
        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            emotion, confidence = self.predict_emotion(face_roi)
            
            # Get color
            color = self.emotion_colors.get(emotion, (255, 255, 255))
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
            
            # Draw label
            label = f"{emotion} ({confidence:.0%})"
            cv2.putText(frame, label, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            results['faces'].append({
                'emotion': emotion,
                'confidence': float(confidence),
                'position': {'x': int(x), 'y': int(y), 'w': int(w), 'h': int(h)}
            })
        
        # Convert frame to base64
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        results['image'] = img_base64
        
        return results

# Create detector instance
detector = WebMLDetector()

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    """Start camera endpoint"""
    success = detector.start_camera()
    return jsonify({'success': success, 'status': 'success' if success else 'error'})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop camera endpoint"""
    success = detector.stop_camera()
    return jsonify({'success': success, 'status': 'success' if success else 'error'})

@app.route('/capture', methods=['POST'])
def capture():
    """Capture and analyze frame"""
    results = detector.capture_and_analyze()
    if results:
        return jsonify(results)
    return jsonify({'error': 'Camera not running'}), 400

def generate_frames():
    """Generator for video streaming"""
    while True:
        frame = detector.get_frame()
        if frame is None:
            break
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    """Get system status"""
    return jsonify({
        'camera_running': detector.is_running,
        'model_loaded': detector.model is not None
    })

if __name__ == '__main__':
    print("=" * 70)
    print("ML EMOTION DETECTION WEB APPLICATION")
    print("=" * 70)
    print("Starting server at http://127.0.0.1:5500")
    print("Open your browser and navigate to the URL above")
    print("=" * 70)
    app.run(host='127.0.0.1', port=5500, debug=False, threaded=True)
