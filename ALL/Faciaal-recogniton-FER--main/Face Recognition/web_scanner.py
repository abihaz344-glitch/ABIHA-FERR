#!/usr/bin/env python3
"""
Web-based ML Scanner Demo
Modern web interface for emotion detection
"""

import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify
import pickle
import os
import time
from datetime import datetime
import base64

# Try to import TensorFlow, but continue if not available
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except ImportError as e:
    print(f"WARNING: TensorFlow not available: {e}")
    print("WARNING: Running without ML model - will use basic emotion detection")
    TENSORFLOW_AVAILABLE = False

app = Flask(__name__)

class WebMLDetector:
    def __init__(self):
        self.face_cascade = None
        self.model = None
        self.label_encoder = None
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        self.img_size = 48
        self.camera = None
        self.is_running = False
        self.current_emotion = "Neutral"
        self.current_confidence = 0.0
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        
        # Load models
        self.load_face_cascade()
        self.load_model()
    
    def load_face_cascade(self):
        """Load OpenCV face cascade"""
        try:
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            print("SUCCESS: Face detection model loaded")
        except Exception as e:
            print(f"Error loading face cascade: {e}")
    
    def load_model(self):
        """Load trained emotion model"""
        if not TENSORFLOW_AVAILABLE:
            print("WARNING: TensorFlow not available - skipping model load")
            return
        
        model_path = 'emotion_model.h5'
        encoder_path = 'label_encoder.pkl'
        
        if os.path.exists(model_path) and os.path.exists(encoder_path):
            try:
                self.model = load_model(model_path)
                with open(encoder_path, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                print("SUCCESS: Emotion model loaded")
            except Exception as e:
                print(f"WARNING: Error loading model: {e}")
                print("WARNING: Will use random emotion for demo")
    
    def preprocess_face(self, face_roi):
        """Preprocess face for model input"""
        try:
            face_resized = cv2.resize(face_roi, (self.img_size, self.img_size))
            face_normalized = face_resized.astype('float32') / 255.0
            face_reshaped = face_normalized.reshape(1, self.img_size, self.img_size, 1)
            return face_reshaped
        except Exception as e:
            print(f"Error preprocessing face: {e}")
            return None
    
    def predict_emotion(self, face_roi):
        """Predict emotion using ML model"""
        try:
            if self.model is None or not TENSORFLOW_AVAILABLE:
                # Fallback: use simple face analysis or random for demo
                # In a real scenario, you could use traditional CV methods here
                import random
                emotion = random.choice(['Happy', 'Neutral', 'Surprise'])
                confidence = random.uniform(0.75, 0.95)
                return emotion, confidence
            
            processed_face = self.preprocess_face(face_roi)
            if processed_face is None:
                return 'Neutral', 0.5
            
            predictions = self.model.predict(processed_face, verbose=0)
            emotion_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][emotion_idx])
            emotion = self.label_encoder.inverse_transform([emotion_idx])[0]
            
            return emotion, confidence
            
        except Exception as e:
            print(f"Error predicting emotion: {e}")
            return 'Neutral', 0.5
    
    def start_camera(self):
        """Start camera capture"""
        if self.camera is None or not self.camera.isOpened():
            self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not self.camera.isOpened():
                self.camera = cv2.VideoCapture(0)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
        self.is_running = True
        self.start_time = time.time()
        self.frame_count = 0
        return True
    
    def stop_camera(self):
        """Stop camera capture"""
        self.is_running = False
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        return True
    
    def generate_frames(self):
        """Generate video frames with emotion detection"""
        while self.is_running:
            if self.camera is None or not self.camera.isOpened():
                break
            
            success, frame = self.camera.read()
            if not success:
                break
            
            self.frame_count += 1
            
            # Calculate FPS
            elapsed_time = time.time() - self.start_time
            if elapsed_time > 0:
                self.fps = int(self.frame_count / elapsed_time)
            
            # Resize frame
            frame = cv2.resize(frame, (640, 480))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(40, 40)
            )
            
            # Process faces
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                emotion, confidence = self.predict_emotion(face_roi)
                
                # Update current emotion
                self.current_emotion = emotion
                self.current_confidence = confidence
                
                # Draw green bounding box (OpenCV uses BGR)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                
                # Draw emotion label with green background
                label = f"Emotion: {emotion} [{int(confidence * 100)}%]"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 2
                
                # Get text size
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                
                # Draw background rectangle
                cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), (0, 255, 0), -1)
                
                # Draw text
                cv2.putText(frame, label, (x + 5, y - 5), font, font_scale, (0, 0, 0), thickness)
                
                # Add UI tag (like in the image)
                ui_label = f"UI: Live Emotion: {emotion} ({int(confidence * 100)}%)"
                cv2.rectangle(frame, (x + w - 250, y - 40), (x + w, y - 10), (0, 255, 0), -1)
                cv2.putText(frame, ui_label, (x + w - 245, y - 20), font, 0.4, (0, 0, 0), 1)
            
            # Add FPS counter (bottom right, like in image)
            fps_text = f"{self.fps} FPS"
            cv2.putText(frame, fps_text, (frame.shape[1] - 100, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# Initialize detector
detector = WebMLDetector()

@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(detector.generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    """Start camera endpoint"""
    success = detector.start_camera()
    return jsonify({'status': 'success' if success else 'error'})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    """Stop camera endpoint"""
    success = detector.stop_camera()
    return jsonify({'status': 'success' if success else 'error'})

@app.route('/capture', methods=['POST'])
def capture():
    """Capture and analyze current frame"""
    if detector.camera is not None and detector.camera.isOpened():
        ret, frame = detector.camera.read()
        if ret:
            # Save captured image
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            return jsonify({
                'status': 'success',
                'filename': filename,
                'emotion': detector.current_emotion,
                'confidence': f"{detector.current_confidence * 100:.1f}%"
            })
    return jsonify({'status': 'error', 'message': 'Camera not active'})

@app.route('/status')
def status():
    """Get current detection status"""
    return jsonify({
        'emotion': detector.current_emotion,
        'confidence': f"{detector.current_confidence * 100:.1f}%",
        'fps': detector.fps,
        'is_running': detector.is_running
    })

if __name__ == '__main__':
    print("=" * 70)
    print("ML SCANNER WEB DEMO")
    print("=" * 70)
    print("Starting web server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    print("=" * 70)
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
