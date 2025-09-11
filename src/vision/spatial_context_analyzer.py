"""
Spatial Context Analyzer - Enhanced contextual awareness for individual objects

This module provides detailed spatial and contextual analysis for each detected object
by combining object crops with broader scene understanding for better labeling accuracy.

Architecture:
- Object Context Extraction: Creates focused crops with environmental context
- Spatial Reference Mapping: Shows object location within broader scene
- Individual Analysis: ChatGPT analyzes each object with full spatial awareness
- Confidence Integration: Combines YOLOE + Vision API confidences intelligently
"""

import cv2
import numpy as np
import logging
from typing import List, Dict, Any, Tuple, Optional, Union
from PIL import Image, ImageDraw, ImageFont
import io
import base64
import time
from pathlib import Path
from dataclasses import dataclass

from ..utils.image_optimizer import image_optimizer

logger = logging.getLogger(__name__)


@dataclass
class SpatialContextConfig:
    """Configuration for spatial context analysis"""
    context_padding_ratio: float = 0.3      # 30% padding around object
    min_context_size: int = 224              # Minimum context window size
    max_context_size: int = 512              # Maximum context window size
    spatial_ref_size: int = 400              # Spatial reference image max size
    batch_size: int = 5                      # Objects per batch
    confidence_threshold: float = 0.15       # Skip objects below this confidence
    enable_caching: bool = True              # Cache analysis results
    timeout_seconds: int = 30                # API timeout
    max_retries: int = 2                     # API retry attempts


class SpatialContextAnalyzer:
    """
    Enhanced contextual analysis for individual objects using spatial awareness.
    
    Key Features:
    1. Object Context Extraction - Creates focused crops with surrounding context
    2. Spatial Reference Generation - Shows object location in full scene
    3. Individual Object Analysis - ChatGPT analyzes with spatial awareness
    4. Confidence Synthesis - Intelligent confidence combining
    5. Batch Processing - Efficient handling of multiple objects
    """
    
    def __init__(self, config: Any, spatial_config: Optional[SpatialContextConfig] = None):
        self.config = config
        self.spatial_config = spatial_config or SpatialContextConfig()
        
        # API configuration
        self.timeout = getattr(config, 'api_timeout', self.spatial_config.timeout_seconds)
        self.max_retries = getattr(config, 'max_retries', self.spatial_config.max_retries)
        
        # Caching
        self.analysis_cache = {} if self.spatial_config.enable_caching else None
        
        # Performance tracking
        self.processing_stats = {
            'objects_analyzed': 0,
            'api_calls_made': 0,
            'cache_hits': 0,
            'failed_analyses': 0,
            'total_processing_time': 0
        }
        
        logger.info("SpatialContextAnalyzer initialized")
    
    def analyze_objects_with_spatial_context(
        self, 
        image_path: str, 
        objects: List[Any], 
        scene_context: Dict[str, Any],
        vision_client
    ) -> List[Dict[str, Any]]:
        """
        Analyze each object with spatial and environmental context
        
        Args:
            image_path: Path to original image
            objects: List of detected objects with bbox, class, confidence
            scene_context: Overall scene analysis from ContextAnalyzer
            vision_client: OpenAI vision client
            
        Returns:
            List of enhanced object analyses with contextual information
        """
        start_time = time.time()
        logger.info(f"🎯 Analyzing {len(objects)} objects with spatial context")
        
        # Load and validate image
        original_image = self._load_and_validate_image(image_path)
        if original_image is None:
            return []
        
        # Filter objects by confidence
        filtered_objects = self._filter_objects_by_confidence(objects)
        logger.info(f"Filtered to {len(filtered_objects)} objects (conf >= {self.spatial_config.confidence_threshold})")
        
        # Create processing batches
        object_batches = self._create_object_batches(filtered_objects)
        
        enhanced_objects = []
        
        # Process each batch
        for batch_idx, batch in enumerate(object_batches):
            logger.info(f"Processing batch {batch_idx + 1}/{len(object_batches)} ({len(batch)} objects)")
            
            batch_results = self._process_object_batch(
                original_image, image_path, batch, scene_context, vision_client, batch_idx
            )
            
            enhanced_objects.extend(batch_results)
            
            # Rate limiting between batches
            if batch_idx < len(object_batches) - 1:
                time.sleep(0.5)  # Brief pause to avoid rate limits
        
        # Update statistics
        processing_time = time.time() - start_time
        self.processing_stats['total_processing_time'] += processing_time
        self.processing_stats['objects_analyzed'] += len(enhanced_objects)
        
        logger.info(f"✅ Spatial analysis completed in {processing_time:.2f}s")
        self._log_processing_stats()
        
        return enhanced_objects
    
    def _load_and_validate_image(self, image_path: str) -> Optional[np.ndarray]:
        """Load and validate image file"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not load image: {image_path}")
                return None
            
            h, w = image.shape[:2]
            logger.debug(f"Loaded image: {w}x{h}")
            return image
            
        except Exception as e:
            logger.error(f"Image loading failed: {e}")
            return None
    
    def _filter_objects_by_confidence(self, objects: List[Any]) -> List[Any]:
        """Filter objects by confidence threshold"""
        return [
            obj for obj in objects 
            if getattr(obj, 'yoloe_confidence', 0) >= self.spatial_config.confidence_threshold
        ]
    
    def _create_object_batches(self, objects: List[Any]) -> List[List[Any]]:
        """Create processing batches for efficient API usage"""
        batch_size = self.spatial_config.batch_size
        if batch_size <= 0:
            return [objects]
        
        batches = []
        for i in range(0, len(objects), batch_size):
            batches.append(objects[i:i + batch_size])
        
        return batches
    
    def _process_object_batch(
        self, 
        original_image: np.ndarray,
        image_path: str,
        objects: List[Any],
        scene_context: Dict[str, Any],
        vision_client,
        batch_idx: int
    ) -> List[Dict[str, Any]]:
        """Process a batch of objects"""
        batch_results = []
        
        for i, obj in enumerate(objects):
            obj_id = batch_idx * self.spatial_config.batch_size + i + 1
            
            try:
                # Check cache first
                cache_key = self._generate_cache_key(image_path, obj, obj_id)
                if self.analysis_cache and cache_key in self.analysis_cache:
                    logger.debug(f"Cache hit for object #{obj_id}")
                    self.processing_stats['cache_hits'] += 1
                    batch_results.append(self.analysis_cache[cache_key])
                    continue
                
                # Create contextual analysis
                analysis_result = self._analyze_single_object_with_context(
                    original_image, obj, scene_context, vision_client, obj_id
                )
                
                # Cache successful result
                if self.analysis_cache and analysis_result:
                    self.analysis_cache[cache_key] = analysis_result
                
                batch_results.append(analysis_result)
                
            except Exception as e:
                logger.error(f"Failed to analyze object #{obj_id}: {e}")
                self.processing_stats['failed_analyses'] += 1
                batch_results.append(self._create_fallback_analysis(obj, obj_id))
        
        return batch_results
    
    def _analyze_single_object_with_context(
        self,
        original_image: np.ndarray,
        obj: Any,
        scene_context: Dict[str, Any],
        vision_client,
        obj_id: int
    ) -> Dict[str, Any]:
        """Analyze a single object with full contextual awareness"""
        
        # Step 1: Create contextual crop
        context_crop, crop_info = self._create_contextual_crop(original_image, obj, obj_id - 1)
        
        # Step 2: Create spatial reference
        # Note: For single object analysis, we'll create a simplified spatial reference
        spatial_ref = self._create_spatial_reference_single(original_image, obj, obj_id - 1)
        
        # Step 3: Run contextual analysis
        analysis = self._run_contextual_analysis(
            context_crop, spatial_ref, obj, scene_context, vision_client, obj_id, crop_info
        )
        
        # Step 4: Create enhanced result
        return {
            'object_id': obj_id,
            'original_object': obj,
            'contextual_analysis': analysis,
            'spatial_info': crop_info,
            'confidence_scores': self._calculate_confidence_scores(obj, analysis)
        }
    
    def _create_contextual_crop(
        self, 
        image: np.ndarray, 
        obj: Any, 
        obj_idx: int
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Create focused crop of object with surrounding context
        
        Returns:
            Tuple of (context_crop_image, crop_metadata)
        """
        h, w = image.shape[:2]
        
        # Get object bounding box
        bbox = getattr(obj, 'bbox', [0, 0, 100, 100])
        x1, y1, x2, y2 = [int(c) for c in bbox]
        
        # Calculate object properties
        obj_width = max(1, x2 - x1)
        obj_height = max(1, y2 - y1)
        obj_center_x = (x1 + x2) / 2
        obj_center_y = (y1 + y2) / 2
        
        # Calculate context padding
        padding_ratio = self.spatial_config.context_padding_ratio
        padding_x = int(obj_width * padding_ratio)
        padding_y = int(obj_height * padding_ratio)
        
        # Ensure minimum context size
        min_half_size = self.spatial_config.min_context_size // 2
        padding_x = max(padding_x, min_half_size - obj_width // 2)
        padding_y = max(padding_y, min_half_size - obj_height // 2)
        
        # Calculate crop bounds with padding
        crop_x1 = max(0, int(obj_center_x - (obj_width / 2 + padding_x)))
        crop_y1 = max(0, int(obj_center_y - (obj_height / 2 + padding_y)))
        crop_x2 = min(w, int(obj_center_x + (obj_width / 2 + padding_x)))
        crop_y2 = min(h, int(obj_center_y + (obj_height / 2 + padding_y)))
        
        # Enforce maximum context size
        crop_width = crop_x2 - crop_x1
        crop_height = crop_y2 - crop_y1
        max_size = self.spatial_config.max_context_size
        
        if crop_width > max_size:
            excess = crop_width - max_size
            crop_x1 += excess // 2
            crop_x2 -= excess - excess // 2
            
        if crop_height > max_size:
            excess = crop_height - max_size
            crop_y1 += excess // 2
            crop_y2 -= excess - excess // 2
        
        # Extract crop
        context_crop = image[crop_y1:crop_y2, crop_x1:crop_x2].copy()
        
        # Highlight target object in crop
        rel_x1 = max(0, x1 - crop_x1)
        rel_y1 = max(0, y1 - crop_y1)
        rel_x2 = min(context_crop.shape[1], x2 - crop_x1)
        rel_y2 = min(context_crop.shape[0], y2 - crop_y1)
        
        # Draw highlighting (yellow box)
        cv2.rectangle(context_crop, (rel_x1, rel_y1), (rel_x2, rel_y2), 
                     (0, 255, 255), 3)
        
        # Add target label
        label = f"TARGET #{obj_idx + 1}"
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        
        # Draw label background
        cv2.rectangle(context_crop, (rel_x1, rel_y1 - 25), 
                     (rel_x1 + label_size[0] + 10, rel_y1), (0, 255, 255), -1)
        
        # Draw label text
        cv2.putText(context_crop, label, (rel_x1 + 5, rel_y1 - 8), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        # Create crop metadata
        crop_info = {
            'crop_bounds': (crop_x1, crop_y1, crop_x2, crop_y2),
            'object_bounds_in_crop': (rel_x1, rel_y1, rel_x2, rel_y2),
            'context_padding': {
                'horizontal': padding_x,
                'vertical': padding_y,
                'ratio': padding_ratio
            },
            'crop_size': context_crop.shape[:2],
            'original_size': (h, w)
        }
        
        return context_crop, crop_info
    
    def _create_spatial_reference_single(
        self, 
        image: np.ndarray, 
        target_obj: Any, 
        target_idx: int
    ) -> np.ndarray:
        """
        Create spatial reference showing object location in scene
        """
        h, w = image.shape[:2]
        
        # Scale down for reference
        max_ref_size = self.spatial_config.spatial_ref_size
        scale_factor = min(max_ref_size / w, max_ref_size / h)
        
        ref_w = int(w * scale_factor)
        ref_h = int(h * scale_factor)
        
        spatial_ref = cv2.resize(image, (ref_w, ref_h))
        
        # Draw target object
        bbox = getattr(target_obj, 'bbox', [0, 0, 100, 100])
        x1, y1, x2, y2 = [int(c * scale_factor) for c in bbox]
        
        # Highlight target with thick yellow border
        cv2.rectangle(spatial_ref, (x1, y1), (x2, y2), (0, 255, 255), 4)
        
        # Add target label
        label = f"TARGET #{target_idx + 1}"
        cv2.putText(spatial_ref, label, (x1, max(y1 - 10, 15)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Add scene overview title
        cv2.putText(spatial_ref, "SCENE LOCATION", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return spatial_ref
    
    def _run_contextual_analysis(
        self,
        context_crop: np.ndarray,
        spatial_ref: np.ndarray,
        obj: Any,
        scene_context: Dict[str, Any],
        vision_client,
        obj_id: int,
        crop_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Run contextual analysis via Vision API"""
        
        try:
            # Convert images to base64
            context_b64 = self._image_to_base64(context_crop)
            spatial_b64 = self._image_to_base64(spatial_ref)
            
            if not context_b64 or not spatial_b64:
                return self._create_error_analysis("Image encoding failed", obj_id)
            
            # Build analysis prompt
            prompt = self._build_contextual_prompt(obj, scene_context, obj_id, crop_info)
            
            # Make API call with retry logic
            response = self._call_vision_api_with_retry(
                vision_client, prompt, context_b64, spatial_b64
            )
            
            # Parse response
            analysis = self._parse_contextual_analysis(response, obj_id)
            self.processing_stats['api_calls_made'] += 1
            
            return analysis
            
        except Exception as e:
            logger.error(f"Contextual analysis failed for object #{obj_id}: {e}")
            self.processing_stats['failed_analyses'] += 1
            return self._create_error_analysis(str(e), obj_id)
    
    def _build_contextual_prompt(
        self, 
        obj: Any, 
        scene_context: Dict[str, Any], 
        obj_id: int,
        crop_info: Dict[str, Any]
    ) -> str:
        """Build contextual analysis prompt for Vision API"""
        
        yoloe_class = getattr(obj, 'yoloe_class', 'unknown')
        yoloe_confidence = getattr(obj, 'yoloe_confidence', 0)
        scene_type = scene_context.get('scene_type', 'unknown')
        scene_desc = scene_context.get('description', '')
        
        prompt = f"""You are analyzing Object #{obj_id} with enhanced spatial contextual awareness.

SCENE CONTEXT:
- Scene Type: {scene_type}
- Scene Description: {scene_desc}
- Main Activity: {scene_context.get('activity', 'unknown')}

YOLOE INITIAL DETECTION:
- Detected as: "{yoloe_class}"
- Confidence: {yoloe_confidence:.2f}

IMAGES PROVIDED:
1. CONTEXT CROP: Shows the target object (highlighted in YELLOW) with surrounding environmental context
2. SCENE LOCATION: Shows where this object is positioned within the broader scene

ANALYSIS REQUIRED:
Provide detailed contextual analysis in this exact format:

OBJECT IDENTIFICATION:
- What is this object specifically?
- How confident are you? (0-100%)

CONTEXTUAL CLUES:
- What surrounding objects/environment help identify this?
- How does its location in the scene help determine what it is?
- What functional relationships does it have with nearby elements?

REFINED LABEL:
- Most accurate label for this object based on all context
- Why is this better than "{yoloe_class}"?

SPATIAL ANALYSIS:
- Where is this object located in the scene?
- Does its placement make functional sense?

CONFIDENCE REASONING:
- What makes you confident/uncertain about this identification?
- What contextual evidence supports your conclusion?

Be specific and use the scene type, spatial location, and surrounding context to make informed identifications that go beyond generic object categories."""
        
        return prompt
    
    def _call_vision_api_with_retry(
        self, 
        vision_client, 
        prompt: str, 
        context_b64: str, 
        spatial_b64: str
    ) -> str:
        """Call Vision API with retry logic"""
        
        for attempt in range(self.max_retries):
            try:
                response = vision_client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{context_b64}"}
                                },
                                {
                                    "type": "image_url", 
                                    "image_url": {"url": f"data:image/jpeg;base64,{spatial_b64}"}
                                }
                            ]
                        }
                    ],
                    max_tokens=800,
                    timeout=self.timeout
                )
                
                return response.choices[0].message.content
                
            except Exception as e:
                logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    raise
    
    def _parse_contextual_analysis(self, response: str, obj_id: int) -> Dict[str, Any]:
        """Parse Vision API response into structured analysis"""
        
        analysis = {
            'object_id': obj_id,
            'raw_response': response,
            'refined_label': 'unknown',
            'confidence': 50,  # Default confidence
            'contextual_clues': [],
            'spatial_analysis': '',
            'reasoning': '',
            'functional_relationships': []
        }
        
        if not response:
            return analysis
        
        lines = response.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Parse sections
            upper_line = line.upper()
            
            if 'REFINED LABEL:' in upper_line:
                current_section = 'label'
                if ':' in line:
                    label_text = line.split(':', 1)[-1].strip()
                    if label_text and not any(kw in label_text.upper() for kw in ['WHY', 'BETTER']):
                        analysis['refined_label'] = label_text.split('.')[0].strip()
            
            elif 'CONFIDENCE' in upper_line and ('%' in line or 'CONFIDENT' in upper_line):
                # Extract confidence percentage
                import re
                conf_match = re.search(r'(\d+)%', line)
                if conf_match:
                    analysis['confidence'] = min(100, max(0, int(conf_match.group(1))))
                current_section = 'confidence'
            
            elif 'CONTEXTUAL CLUES:' in upper_line:
                current_section = 'clues'
            
            elif 'SPATIAL ANALYSIS:' in upper_line:
                current_section = 'spatial'
                # Extract content from same line if present
                if ':' in line:
                    spatial_text = line.split(':', 1)[-1].strip()
                    if spatial_text:
                        analysis['spatial_analysis'] = spatial_text
            
            elif 'CONFIDENCE REASONING:' in upper_line or 'REASONING:' in upper_line:
                current_section = 'reasoning'
                if ':' in line:
                    reasoning_text = line.split(':', 1)[-1].strip()
                    if reasoning_text:
                        analysis['reasoning'] = reasoning_text
            
            # Process content based on current section
            elif current_section == 'clues' and line.startswith('-'):
                clue = line[1:].strip()
                if clue:
                    analysis['contextual_clues'].append(clue)
            
            elif current_section == 'spatial' and not analysis['spatial_analysis']:
                if not any(header in upper_line for header in ['CONFIDENCE', 'REASONING', 'LABEL']):
                    analysis['spatial_analysis'] = line
            
            elif current_section == 'reasoning' and not analysis['reasoning']:
                if not any(header in upper_line for header in ['SPATIAL', 'CONTEXTUAL', 'LABEL']):
                    analysis['reasoning'] = line
                    
            elif current_section == 'label' and not analysis['refined_label']:
                if not any(kw in upper_line for kw in ['CONFIDENCE', 'CONTEXTUAL', 'SPATIAL', 'WHY', 'BETTER']):
                    analysis['refined_label'] = line.split('.')[0].strip()
        
        # Ensure we have a refined label
        if not analysis['refined_label'] or analysis['refined_label'] == 'unknown':
            # Try to extract from raw response
            import re
            label_match = re.search(r'most accurate label.+?:(.+?)(?:\n|$)', response, re.IGNORECASE)
            if label_match:
                analysis['refined_label'] = label_match.group(1).strip().split('.')[0]
        
        return analysis
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert OpenCV image to base64 string for Vision API"""
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Use existing image optimizer
            return image_optimizer.optimize_for_vision_api(rgb_image)
            
        except Exception as e:
            logger.error(f"Image to base64 conversion failed: {e}")
            return ""
    
    def _calculate_confidence_scores(self, obj: Any, analysis: Dict[str, Any]) -> Dict[str, float]:
        """Calculate combined confidence scores from multiple sources"""
        
        yoloe_conf = getattr(obj, 'yoloe_confidence', 0)
        vision_conf = analysis.get('confidence', 50) / 100.0
        
        # Weight confidences: Vision API gets higher weight due to contextual analysis
        combined = (yoloe_conf * 0.35) + (vision_conf * 0.65)
        
        return {
            'yoloe_confidence': float(yoloe_conf),
            'vision_confidence': float(vision_conf),
            'combined_confidence': float(combined),
            'confidence_delta': abs(yoloe_conf - vision_conf)
        }
    
    def _generate_cache_key(self, image_path: str, obj: Any, obj_id: int) -> str:
        """Generate cache key for object analysis"""
        bbox = getattr(obj, 'bbox', [0, 0, 0, 0])
        yoloe_class = getattr(obj, 'yoloe_class', 'unknown')
        
        # Create deterministic key
        key_components = [
            Path(image_path).name,
            f"id_{obj_id}",
            f"bbox_{bbox[0]:.0f}_{bbox[1]:.0f}_{bbox[2]:.0f}_{bbox[3]:.0f}",
            f"class_{yoloe_class}",
        ]
        
        return "_".join(key_components)
    
    def _create_fallback_analysis(self, obj: Any, obj_id: int) -> Dict[str, Any]:
        """Create fallback analysis when processing fails"""
        return {
            'object_id': obj_id,
            'original_object': obj,
            'contextual_analysis': {
                'object_id': obj_id,
                'refined_label': getattr(obj, 'yoloe_class', 'unknown'),
                'confidence': 30,  # Low confidence for fallback
                'contextual_clues': ['Analysis failed - using YOLOE detection only'],
                'spatial_analysis': 'Spatial analysis unavailable',
                'reasoning': 'Fallback to YOLOE detection due to processing error',
                'functional_relationships': []
            },
            'spatial_info': {
                'error': 'Processing failed'
            },
            'confidence_scores': {
                'yoloe_confidence': getattr(obj, 'yoloe_confidence', 0),
                'vision_confidence': 0.0,
                'combined_confidence': getattr(obj, 'yoloe_confidence', 0) * 0.5,
                'confidence_delta': 0.0
            }
        }
    
    def _create_error_analysis(self, error_msg: str, obj_id: int) -> Dict[str, Any]:
        """Create error analysis response"""
        return {
            'object_id': obj_id,
            'refined_label': 'error',
            'confidence': 0,
            'contextual_clues': [f'Error: {error_msg}'],
            'spatial_analysis': f'Analysis failed: {error_msg}',
            'reasoning': f'Processing error occurred: {error_msg}',
            'functional_relationships': []
        }
    
    def _log_processing_stats(self) -> None:
        """Log current processing statistics"""
        stats = self.processing_stats
        logger.info(f"📊 Processing Stats: Objects: {stats['objects_analyzed']}, "
                   f"API Calls: {stats['api_calls_made']}, Cache Hits: {stats['cache_hits']}, "
                   f"Failures: {stats['failed_analyses']}")
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics"""
        return self.processing_stats.copy()
    
    def clear_cache(self) -> None:
        """Clear analysis cache"""
        if self.analysis_cache:
            self.analysis_cache.clear()
            logger.info("Analysis cache cleared")