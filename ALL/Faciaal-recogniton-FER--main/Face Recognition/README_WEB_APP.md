# ML Emotion Detection - Web Application

A modern web-based interface for real-time emotion detection using Machine Learning.

## Features

- 🎥 **Live Camera Feed** - Always shows camera in browser window
- 🤖 **CNN-based Emotion Detection** - Uses trained neural network
- 📸 **Capture & Analyze** - Take snapshots with emotion analysis
- 🎨 **Modern UI** - Clean, dark-themed interface matching your design
- 🌐 **Browser-based** - No need for OpenCV windows

## Quick Start

### Option 1: Double-Click to Run (Easiest)
Simply double-click `START_ML_CAMERA.bat` and the application will:
- Start the web server automatically
- Open your browser to the camera interface
- Show the ML Scanner Demo window

### Option 2: Run from Command Line
```bash
python start_web_app.py
```

Then open your browser to: `http://127.0.0.1:5500`

### Option 3: Manual Start
```bash
python web_ml_app.py
```

Then navigate to `http://127.0.0.1:5500` in your browser.

## How to Use

1. **Start the Application**
   - Double-click `START_ML_CAMERA.bat` or run `python start_web_app.py`
   - The browser will open automatically

2. **Click "Start Camera"**
   - The camera feed will appear in the black video area
   - Emotion detection runs in real-time

3. **Click "Capture & Analyze"**
   - Takes a snapshot of the current frame
   - Shows ML Analysis Results below the camera
   - Displays detected emotions with confidence scores
   - Shows the captured image with face detection box

4. **Click "Stop Camera"**
   - Stops the camera feed
   - Camera can be restarted anytime

5. **Click "×" button**
   - Closes the application
   - Stops the camera if running

## Interface Layout

```
┌─────────────────────────────────┐
│  ML Scanner Demo              × │
├─────────────────────────────────┤
│                                 │
│     Camera Feed Area            │
│     (Black background)          │
│                                 │
├─────────────────────────────────┤
│ [Start] [Stop] [Capture & Analyze] │
├─────────────────────────────────┤
│  ML Analysis Results:           │
│  ┌───────────────────────────┐  │
│  │  Captured Image           │  │
│  │  [Face with green box]    │  │
│  │  Emotion: Happy (92%)     │  │
│  └───────────────────────────┘  │
│                                 │
│  Objects Detected:              │
│  • Person (92%)                 │
│  • Computer (85%)               │
└─────────────────────────────────┘
```

## Emotion Classes

The system detects 7 different emotions:
- 😠 **Angry** (Red)
- 🤢 **Disgust** (Dark Green)
- 😨 **Fear** (Purple)
- 😊 **Happy** (Green)
- 😞 **Sad** (Red)
- 😲 **Surprise** (Orange)
- 😐 **Neutral** (Cyan)

## Technical Details

- **Backend**: Flask web server (Python)
- **ML Model**: Convolutional Neural Network (CNN)
- **Input Size**: 48x48 grayscale images
- **Architecture**: 3 Conv blocks + 2 Dense layers
- **Total Parameters**: 682,215
- **Model File**: emotion_model.h5 (2.67 MB)

## Files

- `START_ML_CAMERA.bat` - Windows launcher (double-click to run)
- `start_web_app.py` - Python launcher with auto-browser
- `web_ml_app.py` - Main Flask web application
- `templates/index.html` - Web interface (matches your design)
- `emotion_model.h5` - Trained ML model
- `label_encoder.pkl` - Label encoder for emotions

## Troubleshooting

### Camera doesn't start
- Make sure your webcam is not being used by another application
- Check camera permissions in Windows settings
- Try restarting the application

### Browser doesn't open automatically
- Manually open browser and go to: http://127.0.0.1:5500
- Make sure port 5500 is not being used by another application

### Server won't start
- Check if another instance is already running
- Make sure Flask is installed: `pip install flask`
- Check requirements: `pip install -r requirements_ml.txt`

### Model not found
- The application will create a new untrained model automatically
- To train the model, use `ml_model_trainer.py` with training data

## Requirements

All dependencies are in `requirements_ml.txt`:
```
opencv-python>=4.5.0
numpy>=1.21.0
tensorflow>=2.8.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
pillow>=8.0.0
flask>=2.0.0
```

Install with:
```bash
pip install -r requirements_ml.txt
```

## Notes

- The camera feed is displayed in real-time through your browser
- Emotion detection happens continuously while camera is running
- Captured images show the analyzed frame with detected emotions
- The interface automatically matches the design you provided
- All processing happens locally on your computer

## Support

For issues or questions:
1. Check the Troubleshooting section above
2. Verify all requirements are installed
3. Make sure your camera is working properly
4. Check the console output for error messages

---

**Enjoy your ML Emotion Detection Web App! 🎭**
