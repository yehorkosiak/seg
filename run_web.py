#!/usr/bin/env python3
"""
Start the YOLOE web interface.
Run this script to launch the web application for sequential object visualization.
"""

import sys
import os
import subprocess

def check_flask():
    """Check if Flask is installed"""
    try:
        import flask
        return True
    except ImportError:
        return False

def install_flask():
    """Install Flask if not present"""
    print("📦 Installing Flask...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'flask>=3.0.0'])
        print("✅ Flask installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install Flask. Please install manually:")
        print("   pip install flask>=3.0.0")
        return False

def main():
    print("🎯 YOLOE Web Interface Launcher")
    print("=" * 40)
    
    # Check Flask installation
    if not check_flask():
        print("⚠️  Flask not found. Installing...")
        if not install_flask():
            return 1
    
    # Import and run the web app
    try:
        from web_app import app
        print("🚀 Starting YOLOE web interface...")
        print("📍 Open your browser to: http://localhost:5001")
        print("⏹️  Press Ctrl+C to stop the server")
        print("-" * 40)
        
        app.run(debug=False, host='0.0.0.0', port=5001)
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all dependencies are installed:")
        print("   pip install -r requirements.txt")
        return 1
    except KeyboardInterrupt:
        print("\n👋 Server stopped. Goodbye!")
        return 0
    except Exception as e:
        print(f"❌ Error starting server: {e}")
        return 1

if __name__ == '__main__':
    exit(main())