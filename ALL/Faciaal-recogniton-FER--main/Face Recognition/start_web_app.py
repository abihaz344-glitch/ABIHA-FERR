#!/usr/bin/env python3
"""
ML Emotion Detection - Web Application Launcher
Automatically starts the web server and opens browser
"""

import webbrowser
import time
import sys
import os

def main():
    """Launch the web application"""
    print("=" * 70)
    print("ML EMOTION DETECTION - WEB APPLICATION")
    print("=" * 70)
    print("")
    print("Starting web server...")
    print("Server will run at: http://127.0.0.1:5500")
    print("")
    print("The browser will open automatically in 3 seconds...")
    print("Press CTRL+C to stop the server")
    print("=" * 70)
    
    # Wait a moment then open browser
    time.sleep(3)
    webbrowser.open('http://127.0.0.1:5500')
    
    # Import and run the Flask app
    from web_ml_app import app
    app.run(host='127.0.0.1', port=5500, debug=False, threaded=True)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[INFO] Server stopped by user")
        sys.exit(0)
