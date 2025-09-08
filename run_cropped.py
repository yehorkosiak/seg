#!/usr/bin/env python3
"""
Launch the cropped objects web interface for YOLOE detection.
"""

import subprocess
import sys
import os

def main():
    """Launch the cropped objects web interface"""
    print("✂️ YOLOE Cropped Objects Interface")
    print("=" * 40)
    
    # Check if Flask is installed
    try:
        import flask
    except ImportError:
        print("📦 Installing Flask...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
    
    # Launch the web app
    print("🚀 Starting cropped objects interface...")
    print("📍 Open your browser to: http://localhost:5002")
    print("⏹️  Press Ctrl+C to stop the server")
    print("-" * 40)
    
    # Run the Flask app
    subprocess.run([sys.executable, "web_app_cropped.py"])

if __name__ == "__main__":
    main()