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
from src.vision.enhanced_pipeline import EnhancedVisionPipeline, EnhancedPipelineConfig
from src.vision.pipeline import VisionConfig
from src.vision.detection_adapter import convert_detections_to_objects

# Load environment variables from .env file
load_dotenv()

# Configure logging with debug for vision pipeline
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('webapp_debug.log')
    ]
)
logger = logging.getLogger(__name__)

# Enable debug logging for vision pipeline components
logging.getLogger('src.vision.enhanced_pipeline').setLevel(logging.DEBUG)
logging.getLogger('src.vision.clean_grid_context_analyzer').setLevel(logging.DEBUG)
logging.getLogger('src.vision.pipeline').setLevel(logging.DEBUG)
logging.getLogger('src.vision.context_analyzer').setLevel(logging.DEBUG)

logger.info("🔍 Debug logging enabled for vision pipeline analysis")

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# In-memory storage for detection results and Vision processing
detection_results = {}
vision_results = {}  # {processing_id: vision_data}
processing_status = {}  # {processing_id: status_info}

# Original Vision configuration for compatibility
vision_config = VisionConfig(
    api_key=os.getenv('OPENAI_API_KEY'),
    use_context=True,
    batch_small_objects=True,
    max_batch_size=4,
    confidence_threshold=0.1,
    vision_threshold=0.9,          # Objects below this confidence get Vision analysis
    model="gpt-4o-mini",
    max_tokens=500,                # Increased for spatial context descriptions
    save_debug_images=False,
    # Enhanced settings for reliability
    api_timeout=30,                # 30 second timeout per API call
    max_retries=3,                 # Retry failed calls up to 3 times
    retry_delay=2,                 # Base delay between retries (seconds)
    max_scene_objects=30           # Skip scene analysis for large scenes
)

# Enhanced Pipeline configuration with simplified prompting for reduced noise/bias
enhanced_config = EnhancedPipelineConfig(
    enable_scene_analysis=False,              # Disabled for simplified prompting
    enable_spatial_analysis=True,
    enable_caching=True,
    enable_simplified_prompting=True,         # Use simplified prompting without scene bias
    
    # Individual Image Analysis (highest accuracy)
    use_individual_image_analysis=True,
    
    batch_size=4,
    min_confidence_threshold=0.1,
    api_timeout=30,
    max_retries=3,
    rate_limit_delay=0.5
)

# Initialize Enhanced Vision pipeline if API key is available
vision_pipeline = None
vision_client = None
if vision_config.api_key:
    try:
        # Create OpenAI client for vision analysis
        from openai import OpenAI
        vision_client = OpenAI(
            api_key=vision_config.api_key,
            timeout=vision_config.api_timeout
        )
        
        # Initialize enhanced pipeline with vision client
        vision_pipeline = EnhancedVisionPipeline(
            vision_config, 
            vision_client=vision_client,
            pipeline_config=enhanced_config
        )
        logger.info("✅ Enhanced GPT Vision pipeline with spatial context initialized")
        logger.info(f"🔍 Vision client status: {'Active' if vision_client else 'None'}")
    except Exception as e:
        logger.warning(f"⚠️  Enhanced Vision pipeline initialization failed: {e}")
else:
    logger.info("ℹ️  GPT Vision disabled (no API key found)")

def classify_objects(object_names):
    """
    Simple LLM-based classification of objects into categories and Personal/Structural types.
    
    Args:
        object_names: List of object names to classify
        
    Returns:
        Dict mapping object names to their classification data
    """
    if not vision_client or not object_names:
        logger.info("🏷️ Classification skipped (no API key or no objects)")
        return {}
    
    try:
        # Create the hierarchical classification prompt
        prompt = f"""Classify these household objects into hierarchical categories and determine if they are Personal or Structural items.

Objects to classify: {', '.join(object_names)}

For each object, respond with JSON in this exact format:
[
  {{
    "object_name": "exact_object_name_from_list",
    "parent_category": "appliances|electronics|equipment|furniture|safety|structure|tools|valuables|vehicles|other",
    "subcategory": "specific subcategory from the list below",
    "classification": "Personal|Structural"
  }}
]

HIERARCHICAL CATEGORIES:

appliances → Dishwasher, Dryer, Microwave, Refrigerator, Stovetop / Oven, Washing Machine, Wine Cabinet, Other
electronics → Audio, Computer, Gaming Console, Smart Device, TV, Other
equipment → Energy, HVAC, Pool / Spa, Workout, Other
furniture → Decor, Indoor, Outdoor, Other
safety → Home Security, Leak Detector, Smoke Detector, Other
structure → Cabinetry, Countertop, Door, Flooring, Lighting, Paint, Plumbing, Roofing, Window, Other
tools → Cleaning, Lawn & Garden, Power Tool, Other
valuables → Antique, Artwork, China, Collectable, Firearm, Jewelry, Musical Instrument, Sports Gear, Other
vehicles → Camper, Car, Motorcycle, Truck, Van, Other
other → Miscellaneous

Classification rules:
- Personal: Items typically owned/used by individuals (phones, computers, artwork, jewelry, sports gear)
- Structural: Items that belong to/are part of the house (built-in appliances, HVAC, plumbing, lighting, flooring)

IMPORTANT - Handle name variations consistently:
- Treat singular and plural forms as the same category (e.g., "Kitchen Cabinet" and "Kitchen Cabinets" both = structure → Cabinetry)
- Ignore minor wording differences for similar objects (e.g., "Cabinet Door", "Kitchen Cabinet", "Kitchen Cabinets" all = structure → Cabinetry)
- Focus on the core object type, not the exact wording

Choose the most specific subcategory that matches each object. If unsure, use "Other" within the appropriate parent category.

Respond only with the JSON array, no other text."""

        logger.info(f"🏷️ Classifying {len(object_names)} objects: {object_names}")
        
        response = vision_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=2000,
            temperature=0.1
        )
        
        # Parse the JSON response
        import json
        content = response.choices[0].message.content.strip()
        
        # Clean up any markdown formatting
        if content.startswith('```json'):
            content = content[7:]
        if content.endswith('```'):
            content = content[:-3]
        content = content.strip()
        
        classifications = json.loads(content)
        
        # Convert to lookup dict with hierarchical structure
        result = {}
        for item in classifications:
            obj_name = item.get('object_name', '')
            parent_category = item.get('parent_category', 'other')
            subcategory = item.get('subcategory', 'Other')
            
            result[obj_name] = {
                'parent_category': parent_category,
                'subcategory': subcategory,
                'category': f"{parent_category.title()} → {subcategory}",  # Display format with proper capitalization
                'classification': item.get('classification', 'Personal')
            }
        
        logger.info(f"✅ Successfully classified {len(result)} objects")
        return result
        
    except Exception as e:
        logger.warning(f"⚠️ Classification failed: {e}")
        return {}

# Helper methods for object alignment fixes
def _find_matching_enhanced_object(detection_index: int, detection_bbox: list, vision_objects: list) -> dict:
    """
    Enhanced object matching with geometric validation fallback
    
    Args:
        detection_index: 0-based detection index
        detection_bbox: [x1, y1, x2, y2] bounding box coordinates
        vision_objects: List of enhanced vision objects
        
    Returns:
        Matching enhanced object or None
    """
    # Primary strategy: Match by original_yoloe_index (1-based)
    target_index = detection_index + 1  # Convert to 1-based
    
    for v_obj in vision_objects:
        if v_obj.get('original_yoloe_index') == target_index:
            logger.info(f"🎯 Found exact index match for object {target_index}")
            return v_obj
    
    # Fallback strategy: Geometric matching using bounding box overlap
    logger.warning(f"⚠️ No index match for object {target_index}, trying geometric matching")
    
    best_match = None
    best_overlap = 0.0
    overlap_threshold = 0.6  # Minimum 60% overlap required
    
    for v_obj in vision_objects:
        enhanced_bbox = v_obj.get('bbox', [])
        if enhanced_bbox and len(enhanced_bbox) == 4:
            overlap = _calculate_bbox_overlap(detection_bbox, enhanced_bbox)
            if overlap > best_overlap and overlap > overlap_threshold:
                best_match = v_obj
                best_overlap = overlap
                logger.info(f"🔄 Geometric match candidate: object {v_obj.get('original_yoloe_index')} with {overlap:.2f} overlap")
    
    if best_match:
        logger.info(f"✅ Using geometric match with {best_overlap:.2f} overlap for detection {detection_index}")
        # Update the matched object to have correct mapping
        best_match['geometric_match'] = True
        best_match['geometric_overlap'] = best_overlap
        return best_match
    else:
        logger.error(f"❌ No suitable match found for detection {detection_index}")
        return None

def _calculate_bbox_overlap(bbox1: list, bbox2: list) -> float:
    """
    Calculate Intersection over Union (IoU) overlap between two bounding boxes
    
    Args:
        bbox1: [x1, y1, x2, y2] first bounding box
        bbox2: [x1, y1, x2, y2] second bounding box
        
    Returns:
        IoU overlap ratio (0.0 to 1.0)
    """
    try:
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection coordinates
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        # Check if there's any intersection
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        # Calculate intersection area
        intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate areas of both boxes
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        # Calculate union area
        union_area = area1 + area2 - intersection_area
        
        # Return IoU
        return intersection_area / union_area if union_area > 0 else 0.0
        
    except (ValueError, IndexError, ZeroDivisionError) as e:
        logger.error(f"Error calculating bbox overlap: {e}")
        return 0.0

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
        
        # We'll classify objects after vision enhancement to use better names
        
        # Load original image
        original_img = cv2.imread(filepath)
        original_rgb = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        # Create base64 encoded original image
        with open(filepath, 'rb') as f:
            original_b64 = base64.b64encode(f.read()).decode()
        
        # Run integrated Enhanced Vision analysis if available
        vision_enhanced_results = None
        if vision_pipeline:
            try:
                logger.info("🔄 Running integrated YOLOE + Enhanced Spatial Context analysis...")
                # Convert detection dicts to objects for enhanced pipeline
                detection_objects = convert_detections_to_objects(yoloe_results['detections'])
                vision_enhanced_results = vision_pipeline.process_image_with_enhanced_context(
                    filepath, 
                    detection_objects, 
                    yoloe_results['model_info']
                )
                logger.info("✅ Enhanced Vision analysis completed")
            except Exception as e:
                logger.warning(f"⚠️ Enhanced Vision analysis failed, falling back to YOLOE only: {e}")
        
        # Get enhanced object names for classification
        enhanced_names = []
        if vision_enhanced_results and 'enhanced_results' in vision_enhanced_results:
            enhanced_objects = vision_enhanced_results['enhanced_results'].get('objects', [])
            enhanced_names = [obj.get('refined_label', '') 
                            for obj in enhanced_objects if obj.get('refined_label')]
        
        # Fallback to YOLOE names if no enhanced names available
        if not enhanced_names:
            enhanced_names = [det['class_name'] for det in yoloe_results['detections']]
        
        # Run simple LLM classification using the enhanced names
        logger.info(f"🔍 DEBUG: enhanced_names length={len(enhanced_names)}, detections length={len(yoloe_results['detections'])}")
        logger.info(f"🔍 DEBUG: enhanced_names={enhanced_names}")
        classifications = classify_objects(enhanced_names)
        logger.info(f"🔍 DEBUG: classifications keys={list(classifications.keys())}")
        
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
            # Enhanced pipeline stores objects in enhanced_results
            enhanced_data = vision_enhanced_results.get('enhanced_results', {}) if vision_enhanced_results else {}
            if enhanced_data and 'objects' in enhanced_data:
                vision_objects = enhanced_data['objects']
                
                # DEBUG: Log available enhanced object IDs and fields
                if i == 0:  # Only log once per request
                    enhanced_ids = [v_obj.get('id') for v_obj in vision_objects]
                    original_indices = [v_obj.get('original_yoloe_index') for v_obj in vision_objects]
                    logger.info(f"🔍 DEBUG: Enhanced object IDs available: {sorted(enhanced_ids)}")
                    logger.info(f"🔍 DEBUG: Enhanced object original_yoloe_indices: {sorted([x for x in original_indices if x is not None])}")
                    logger.info(f"🔍 DEBUG: YOLOE objects count: {len(yoloe_results['detections'])}")
                    # Log first enhanced object structure
                    if vision_objects:
                        first_obj = vision_objects[0]
                        logger.info(f"🔍 DEBUG: First enhanced object keys: {list(first_obj.keys())}")
                
                # CRITICAL FIX: Enhanced object matching with geometric validation fallback
                vision_obj = _find_matching_enhanced_object(i, detection['bbox'], vision_objects)
                
                # DEBUG: Log when object is not found
                if not vision_obj:
                    logger.warning(f"🔍 DEBUG: No enhanced data found for YOLOE object {i} after index and geometric matching")
                
                if vision_obj:
                    # TEMPORARY DEBUG: Add object number to name for troubleshooting
                    object_number = vision_obj.get('original_yoloe_index', i + 1)
                    refined_label = vision_obj.get('refined_label', detection['class_name'])
                    debug_name = f"[#{object_number}] {refined_label}"
                    
                    enhanced_data = {
                        'vision_description': vision_obj.get('spatial_analysis', ''),
                        'enhanced_name': debug_name,  # Temporary debug format
                        'vision_confidence': vision_obj.get('combined_confidence', detection['confidence']),
                        'name_source': vision_obj.get('label_source', 'yoloe'),
                        'attributes': {
                            'contextual_clues': vision_obj.get('contextual_clues', []),
                            'reasoning': vision_obj.get('reasoning', '')
                        },
                        'processing_status': 'completed'
                    }
            
            # TEMPORARY DEBUG: Ensure all objects show their number for troubleshooting
            if 'enhanced_name' not in enhanced_data:
                # Fallback case - no vision enhancement available
                debug_name = f"[#{i + 1}] {detection['class_name']}"
                enhanced_data['enhanced_name'] = debug_name
            
            # Add classification data using enhanced name
            enhanced_name = enhanced_names[i] if i < len(enhanced_names) else detection['class_name']
            classification_data = classifications.get(enhanced_name, {})
            if i == 0:  # Log only for first object to avoid spam
                logger.info(f"🔍 DEBUG: Looking up enhanced_name='{enhanced_name}' -> found={bool(classification_data)}")
            
            cropped_objects.append({
                'id': i,
                'class_name': detection['class_name'],
                'confidence': detection['confidence'],
                'bbox': detection['bbox'],
                'image': cropped_b64,
                'width': x2 - x1,
                'height': y2 - y1,
                'parent_category': classification_data.get('parent_category', 'other'),
                'subcategory': classification_data.get('subcategory', 'Other'),
                'category': classification_data.get('category', 'Other → Other'),
                'classification': classification_data.get('classification', 'Personal'),
                **enhanced_data  # Merge enhanced data if available
            })
        
        # Store complete results (no need for async processing)
        total_cost = 0.0
        scene_context = None
        
        if vision_enhanced_results:
            stats = vision_enhanced_results.get('performance_metrics', {})
            total_cost = 0.0  # Calculate based on actual API usage if needed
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
        
        # Run Enhanced Vision analysis
        update_progress("Analyzing scene and spatial context...")
        # Convert detection dicts to objects for enhanced pipeline
        detection_objects = convert_detections_to_objects(yoloe_results['detections'])
        results = vision_pipeline.process_image_with_enhanced_context(
            image_path, 
            detection_objects, 
            yoloe_results['model_info']
        )
        
        # Process results into web-friendly format
        # Enhanced pipeline stores objects in enhanced_results
        enhanced_results = results.get('enhanced_results', {})
        actual_objects = enhanced_results.get('objects', [])
        
        vision_data = {
            'scene_context': results.get('scene_context'),
            'stats': results.get('performance_metrics', {}),
            'total_cost': 0.0  # Calculate based on API calls if needed
        }
        
        logger.info(f"📊 Processing {len(actual_objects)} enhanced objects")
        
        # Process each object
        for i, obj_data in enumerate(actual_objects):
            vision_data[f"object_{i}"] = {
                'description': obj_data.get('spatial_analysis', ''),
                'enhanced_name': obj_data.get('refined_label', obj_data.get('original_label', 'object')),
                'confidence': obj_data.get('combined_confidence', 0.0),
                'attributes': {
                    'contextual_clues': obj_data.get('contextual_clues', []),
                    'reasoning': obj_data.get('reasoning', ''),
                    'label_source': obj_data.get('label_source', 'yoloe')
                },
                'status': 'completed',
                'source': obj_data.get('label_source', 'yoloe'),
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