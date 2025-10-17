#!/usr/bin/env python3
"""
Quick Start Script for Web Scanner
"""

import subprocess
import webbrowser
import time
import os

def check_dependencies():
    """Check if required packages are installed"""
    try:
        import flask
        import cv2
        import tensorflow
        print("✓ All dependencies installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\n📦 Please install dependencies:")
        print("   pip install -r requirements_ml.txt")
        return False

def main():
    print("=" * 70)
    print("🌐 ML SCANNER WEB DEMO - QUICK START")
    print("=" * 70)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    print("\n🚀 Starting web server...")
    print("📋 The browser will open automatically")
    print("=" * 70)
    
    # Wait a bit then open browser
    time.sleep(2)
    webbrowser.open('http://127.0.0.1:5000')
    
    # Start the Flask app
    subprocess.run(['python', 'web_scanner.py'])

if __name__ == "__main__":
    main()
