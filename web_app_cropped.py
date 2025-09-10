#!/usr/bin/env python3
"""
Web interface for YOLOE + GPT Vision object detection.
Displays cropped objects with enhanced GPT Vision descriptions.
"""

# Standard library imports
import base64
import io
import logging
import os
import time
import uuid
from typing import Dict, Any, Optional

# Third-party imports
import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify
from PIL import Image

# Local imports
from src import YOLOEDetector
from src.vision import VisionPipeline
from src.vision.pipeline import VisionConfig

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# In-memory storage for detection results and Vision processing
detection_results = {}
vision_results = {}  # {processing_id: vision_data}
processing_status = {}  # {processing_id: status_info}

# Enhanced Vision configuration with timeout and optimization settings
vision_config = VisionConfig(
    api_key=os.getenv('OPENAI_API_KEY'),
    use_context=True,
    batch_small_objects=True,
    max_batch_size=4,
    confidence_threshold=0.1,
    vision_threshold=0.9,  # Objects below this confidence get Vision analysis
    model="gpt-4o-mini",
    max_tokens=300,
    save_debug_images=False,
    # Enhanced settings for reliability
    api_timeout=30,        # 30 second timeout per API call
    max_retries=3,         # Retry failed calls up to 3 times
    retry_delay=2,         # Base delay between retries (seconds)
    max_scene_objects=30   # Skip scene analysis for large scenes
)

# Initialize Vision pipeline if API key is available
vision_pipeline = None
if vision_config.api_key:
    try:
        vision_pipeline = VisionPipeline(vision_config)
        logger.info("✅ GPT Vision pipeline initialized")
    except Exception as e:
        logger.warning(f"⚠️  Vision pipeline initialization failed: {e}")
else:
    logger.info("ℹ️  GPT Vision disabled (no API key found)")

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
        yoloe_results = detector.detect_image(filepath, prompt_type='free')
        
        # Load original image
        original_img = cv2.imread(filepath)
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        # Create base64 encoded original image
        with open(filepath, 'rb') as f:
            original_b64 = base64.b64encode(f.read()).decode()
        
        # Run integrated Vision analysis if available
        vision_enhanced_results = None
        if vision_pipeline:
            try:
                logger.info("🔄 Running integrated YOLOE + Vision analysis...")
                vision_enhanced_results = vision_pipeline.process_image(filepath)
                logger.info("✅ Vision enhancement completed")
            except Exception as e:
                logger.warning(f"⚠️ Vision enhancement failed, falling back to YOLOE only: {e}")
        
        # Extract cropped images for each detection
        cropped_objects = []
        for i, detection in enumerate(yoloe_results['detections']):
            # Get bounding box
            x1, y1, x2, y2 = [int(coord) for coord in detection['bbox']]
            
            # Add padding for better visibility - 50% more space around object
            bbox_width = x2 - x1
            bbox_height = y2 - y1
            padding_x = int(bbox_width * 0.25)  # 25% on each side = 50% total increase
            padding_y = int(bbox_height * 0.25)
            
            x1 = max(0, x1 - padding_x)
            y1 = max(0, y1 - padding_y)
            x2 = min(original_rgb.shape[1], x2 + padding_x)
            y2 = min(original_rgb.shape[0], y2 + padding_y)
            
            # Crop the object from original image
            cropped = original_rgb[y1:y2, x1:x2]
            
            # Convert to base64
            pil_img = Image.fromarray(cropped)
            buffer = io.BytesIO()
            pil_img.save(buffer, format='JPEG', quality=85)
            cropped_b64 = base64.b64encode(buffer.getvalue()).decode()
            
            # Get enhanced data from Vision pipeline if available (match by object ID)
            enhanced_data = {}
            if vision_enhanced_results and 'objects' in vision_enhanced_results:
                vision_objects = vision_enhanced_results['objects']
                # Find the vision result for this specific object by ID
                vision_obj = None
                for v_obj in vision_objects:
                    if v_obj.get('id') == i:
                        vision_obj = v_obj
                        break
                
                if vision_obj:
                    enhanced_data = {
                        'vision_description': vision_obj.get('descriptions', {}).get('vision'),
                        'enhanced_name': vision_obj.get('final_name', detection['class_name']),
                        'category': vision_obj.get('category', 'Object'),
                        'vision_confidence': vision_obj.get('combined_confidence', detection['confidence']),
                        'name_source': vision_obj.get('name_source', 'yoloe'),
                        'attributes': vision_obj.get('attributes', {}),
                        'processing_status': 'completed'
                    }
            
            cropped_objects.append({
                'id': i,
                'class_name': detection['class_name'],
                'confidence': detection['confidence'],
                'bbox': detection['bbox'],
                'image': cropped_b64,
                'width': x2 - x1,
                'height': y2 - y1,
                **enhanced_data  # Merge enhanced data if available
            })
        
        # Store complete results (no need for async processing)
        total_cost = 0.0
        scene_context = None
        
        if vision_enhanced_results:
            stats = vision_enhanced_results.get('statistics', {})
            total_cost = stats.get('estimated_cost', 0.0)
            scene_context = vision_enhanced_results.get('scene_context')
        
        detection_results[file_id] = {
            'original_image': original_b64,
            'cropped_objects': cropped_objects,
            'total_objects': len(yoloe_results['detections']),
            'model_info': yoloe_results['model_info'],
            'scene_context': scene_context,
            'total_cost': total_cost,
            'vision_complete': bool(vision_enhanced_results),
            'filepath': filepath
        }
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'total_objects': len(yoloe_results['detections']),
            'vision_enabled': bool(vision_pipeline),
            'vision_complete': bool(vision_enhanced_results),
            'estimated_cost': total_cost,
            'immediate_results': True  # Flag that results are complete
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/results/<file_id>')
def get_results(file_id):
    """Get complete results with integrated Vision data"""
    if file_id not in detection_results:
        return jsonify({'error': 'Results not found'}), 404
    
    data = detection_results[file_id]
    
    # Objects already have enhanced data merged in
    enhanced_objects = []
    for obj in data['cropped_objects']:
        enhanced_objects.append({
            **obj,
            'combined_confidence': obj.get('vision_confidence', obj['confidence']),
            'processing_status': obj.get('processing_status', 'completed')
        })
    
    return jsonify({
        'original_image': data['original_image'],
        'objects': enhanced_objects,
        'scene_context': data.get('scene_context'),
        'total_cost': data.get('total_cost', 0.0),
        'total_objects': data['total_objects'],
        'vision_complete': data.get('vision_complete', False)
    })

@app.route('/api/progress/<processing_id>')
def get_progress(processing_id):
    """Get Vision processing progress"""
    if processing_id not in processing_status:
        return jsonify({'error': 'Processing ID not found'}), 404
        
    progress = processing_status[processing_id]
    return jsonify({
        'status': progress.get('status', 'pending'),
        'completed_objects': progress.get('completed', 0),
        'total_objects': progress.get('total', 0),
        'current_operation': progress.get('operation', ''),
        'api_calls_made': progress.get('api_calls', 0),
        'estimated_cost': progress.get('cost', 0.0),
        'error_message': progress.get('error')
    })

@app.route('/api/vision-status')
def get_vision_status():
    """Get Vision API availability status"""
    return jsonify({
        'vision_enabled': bool(vision_pipeline),
        'api_key_configured': bool(vision_config.api_key),
        'model': vision_config.model if vision_pipeline else None
    })

def process_vision_async(processing_id: str, image_path: str, yoloe_results: Dict[str, Any]):
    """Background Vision processing with progress tracking"""
    try:
        logger.info(f"🔄 Starting Vision processing for {processing_id}")
        
        # Initialize progress tracking
        total_objects = len(yoloe_results['detections'])
        processing_status[processing_id] = {
            'status': 'processing',
            'completed': 0,
            'total': total_objects,
            'operation': 'Initializing Vision analysis...',
            'api_calls': 0,
            'cost': 0.0
        }
        
        if not vision_pipeline:
            raise Exception("Vision pipeline not available")
            
        # Process with Vision pipeline
        def update_progress(operation: str, completed: int = None, api_calls: int = None, cost: float = None):
            if processing_id in processing_status:
                updates = {'operation': operation}
                if completed is not None:
                    updates['completed'] = completed
                if api_calls is not None:
                    updates['api_calls'] = api_calls
                if cost is not None:
                    updates['cost'] = cost
                processing_status[processing_id].update(updates)
        
        # Run Vision analysis
        update_progress("Analyzing scene context...")
        results = vision_pipeline.process_image(image_path)
        
        # Process results into web-friendly format
        vision_data = {
            'scene_context': results.get('scene_context'),
            'stats': results.get('statistics', {}),
            'total_cost': results.get('statistics', {}).get('estimated_cost', 0.0)
        }
        
        # Process each object
        for i, obj_data in enumerate(results.get('objects', [])):
            vision_data[f"object_{i}"] = {
                'description': obj_data.get('descriptions', {}).get('vision'),
                'enhanced_name': obj_data.get('final_name', obj_data.get('yoloe_class', 'object')),
                'confidence': obj_data.get('combined_confidence', 0.0),
                'attributes': obj_data.get('attributes', {}),
                'status': 'completed',
                'source': obj_data.get('name_source', 'yoloe'),
                'combined_confidence': obj_data.get('combined_confidence', 0.0)
            }
        
        # Store final results
        vision_results[processing_id] = vision_data
        processing_status[processing_id]['status'] = 'completed'
        processing_status[processing_id]['operation'] = 'Analysis complete!'
        
        logger.info(f"✅ Vision processing complete for {processing_id}")
        
    except Exception as e:
        logger.error(f"❌ Vision processing error for {processing_id}: {e}")
        processing_status[processing_id] = {
            'status': 'error',
            'error': str(e),
            'completed': processing_status.get(processing_id, {}).get('completed', 0),
            'operation': f'Error: {str(e)}'
        }


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5003)