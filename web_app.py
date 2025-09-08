#!/usr/bin/env python3
"""
Web interface for YOLOE object detection with sequential visualization.
Shows detected objects appearing one by one on the original image.
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import json
import base64
import io
from PIL import Image
import numpy as np
import cv2
from src import YOLOEDetector, Visualizer
import tempfile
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
    return render_template('index.html')

@app.route('/viewer')
def viewer():
    """Object visualization page"""
    return render_template('viewer.html')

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
        
        # Create base64 encoded original image
        with open(filepath, 'rb') as f:
            original_b64 = base64.b64encode(f.read()).decode()
        
        # Store results in memory instead of sending large base64 data
        detection_results[file_id] = {
            'original_image': original_b64,
            'detections': results['detections'],
            'model_info': results['model_info'],
            'filepath': filepath  # Keep file for individual rendering
        }
        
        # Clean up uploaded file
        # os.remove(filepath)  # Keep for now, we'll need it for individual renders
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'total_objects': len(results['detections']),
            'confidence_used': confidence
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/results/<file_id>')
def get_results(file_id):
    """Get detection results for a file"""
    if file_id not in detection_results:
        return jsonify({'error': 'Results not found'}), 404
    
    data = detection_results[file_id]
    return jsonify({
        'original_image': data['original_image'],
        'total_objects': len(data['detections']),
        'detections': [{
            'id': i,
            'bbox': det['bbox'],
            'confidence': det['confidence'],
            'class_name': det['class_name']
        } for i, det in enumerate(data['detections'])]
    })

@app.route('/api/detection/<file_id>/<int:detection_id>')
def get_detection_image(file_id, detection_id):
    """Get individual detection visualization"""
    if file_id not in detection_results:
        return jsonify({'error': 'Results not found'}), 404
    
    data = detection_results[file_id]
    if detection_id >= len(data['detections']):
        return jsonify({'error': 'Detection not found'}), 404
    
    try:
        # Create individual visualization
        detection = data['detections'][detection_id]
        single_result = {
            'detections': [detection],
            'model_info': data['model_info']
        }
        
        visualizer = Visualizer(show_masks=True, show_boxes=True)
        vis_image = visualizer.visualize_detections(
            data['filepath'],
            single_result,
            include_legend=False,
            include_info_panel=False,
            include_histogram=False
        )
        
        # Convert to base64
        _, buffer = cv2.imencode('.jpg', vis_image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        detection_b64 = base64.b64encode(buffer).decode()
        
        return jsonify({'image': detection_b64})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/static/<path:filename>')
def static_files(filename):
    """Serve static files"""
    return send_from_directory('static', filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)