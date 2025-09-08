#!/usr/bin/env python3
"""
Web interface for YOLOE object detection showing cropped objects.
Displays each detected object as a cropped image from the original.
"""

from flask import Flask, render_template, request, jsonify
import os
import base64
import io
from PIL import Image
import numpy as np
import cv2
from src import YOLOEDetector
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# In-memory storage for detection results
detection_results = {}

@app.route('/')
def index():
    """Main page with upload interface"""
    return render_template('upload_cropped.html')

@app.route('/gallery')
def gallery():
    """Gallery view of cropped objects"""
    return render_template('gallery.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    """Handle image upload and run detection"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Get parameters
        confidence = float(request.form.get('confidence', 0.1))
        
        # Save uploaded file
        file_id = str(uuid.uuid4())
        filename = f"{file_id}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Run YOLOE detection
        detector = YOLOEDetector(confidence_threshold=confidence)
        results = detector.detect_image(filepath, prompt_type='free')
        
        # Load original image
        original_img = cv2.imread(filepath)
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        # Create base64 encoded original image
        with open(filepath, 'rb') as f:
            original_b64 = base64.b64encode(f.read()).decode()
        
        # Extract cropped images for each detection
        cropped_objects = []
        for i, detection in enumerate(results['detections']):
            # Get bounding box
            x1, y1, x2, y2 = [int(coord) for coord in detection['bbox']]
            
            # Add padding for better visibility
            padding = 10
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(original_rgb.shape[1], x2 + padding)
            y2 = min(original_rgb.shape[0], y2 + padding)
            
            # Crop the object from original image
            cropped = original_rgb[y1:y2, x1:x2]
            
            # Convert to base64
            pil_img = Image.fromarray(cropped)
            buffer = io.BytesIO()
            pil_img.save(buffer, format='JPEG', quality=85)
            cropped_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            cropped_objects.append({
                'id': i,
                'class_name': detection['class_name'],
                'confidence': detection['confidence'],
                'bbox': detection['bbox'],
                'image': cropped_b64,
                'width': x2 - x1,
                'height': y2 - y1
            })
        
        # Store results
        detection_results[file_id] = {
            'original_image': original_b64,
            'cropped_objects': cropped_objects,
            'total_objects': len(results['detections']),
            'model_info': results['model_info']
        }
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'total_objects': len(results['detections'])
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/results/<file_id>')
def get_results(file_id):
    """Get detection results with cropped objects"""
    if file_id not in detection_results:
        return jsonify({'error': 'Results not found'}), 404
    
    data = detection_results[file_id]
    return jsonify({
        'original_image': data['original_image'],
        'cropped_objects': data['cropped_objects'],
        'total_objects': data['total_objects']
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5002)