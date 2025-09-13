"""
Base Vision Pipeline - Orchestrates the hybrid YOLOE + GPT Vision workflow

This is the original pipeline that uses batch processing for GPT Vision analysis.
For individual object analysis with better accuracy, use enhanced_pipeline.py instead.

Features:
- Batch processing of multiple objects in a single GPT call
- Timeout handling and retry logic
- Scene context analysis
- Lower cost but potentially less accurate than enhanced_pipeline

Use this when:
- Processing large numbers of objects efficiently
- Cost is a primary concern
- General scene understanding is sufficient
"""

import os
import base64
import json
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from PIL import Image
import cv2
from openai import OpenAI, APITimeoutError, RateLimitError, APIConnectionError
import logging

from ..yoloe_detector import YOLOEDetector
from .context_analyzer import ContextAnalyzer
from .object_batcher import ObjectBatcher
from .knowledge_synthesizer import KnowledgeSynthesizer
from ..utils.image_optimizer import image_optimizer

logger = logging.getLogger(__name__)


@dataclass
class VisionConfig:
    """Configuration for the Vision Pipeline"""
    use_context: bool = True
    batch_small_objects: bool = True
    max_batch_size: int = 6
    confidence_threshold: float = 0.1
    vision_threshold: float = 0.7  # Objects below this confidence get Vision analysis
    api_key: Optional[str] = None
    model: str = "gpt-4o-mini"
    max_tokens: int = 500
    save_debug_images: bool = False
    # Enhanced timeout and retry settings
    api_timeout: int = 30  # API timeout in seconds
    max_retries: int = 3   # Maximum retry attempts
    retry_delay: int = 2   # Base retry delay in seconds
    max_scene_objects: int = 50  # Skip scene analysis beyond this limit
    

@dataclass
class EnhancedObject:
    """Object with both YOLOE and Vision API analysis"""
    id: int
    bbox: List[float]
    yoloe_class: str
    yoloe_confidence: float
    vision_description: Optional[str] = None
    vision_confidence: Optional[float] = None
    context_based_name: Optional[str] = None
    relationships: List[str] = None
    cropped_image: Optional[np.ndarray] = None
    

class VisionPipeline:
    """
    Hybrid Vision Pipeline combining YOLOE and GPT Vision
    
    Pipeline Stages:
    1. YOLOE Detection - Fast local detection
    2. Smart Batching - Group related objects
    3. Context Analysis - Understand scene
    4. Selective Deep Analysis - Vision API for uncertain objects
    5. Knowledge Synthesis - Merge all information
    """
    
    def __init__(self, config: Optional[VisionConfig] = None):
        self.config = config or VisionConfig()
        
        # Initialize components
        self.yoloe_detector = YOLOEDetector(
            confidence_threshold=self.config.confidence_threshold
        )
        self.context_analyzer = ContextAnalyzer(self.config)
        self.batcher = ObjectBatcher(self.config)
        self.synthesizer = KnowledgeSynthesizer(self.config)
        
        # Initialize OpenAI client if API key provided
        self.vision_client = None
        if self.config.api_key:
            self.vision_client = OpenAI(
                api_key=self.config.api_key,
                timeout=self.config.api_timeout
            )
        elif os.getenv("OPENAI_API_KEY"):
            self.vision_client = OpenAI(timeout=self.config.api_timeout)
            
    def process_image(self, image_path: str) -> Dict[str, Any]:
        """
        Process an image through the complete vision pipeline
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Dictionary containing:
            - objects: List of EnhancedObject instances
            - scene_context: Overall scene understanding
            - relationships: Object relationships
            - statistics: Processing stats (API calls, costs, etc.)
        """
        logger.info(f"Starting vision pipeline for: {image_path}")
        
        # Stage 1: YOLOE Detection
        logger.info("Stage 1: Running YOLOE detection...")
        yoloe_results = self.yoloe_detector.detect_image(image_path, prompt_type='free')
        logger.info(f"Detected {len(yoloe_results['detections'])} objects")
        
        # Load original image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create EnhancedObject instances
        objects = self._create_enhanced_objects(yoloe_results['detections'], image_rgb)
        
        # Stage 2: Smart Batching
        logger.info("Stage 2: Grouping objects for efficient processing...")
        object_groups = self.batcher.group_objects(objects, image_rgb)
        priority_queue = self.batcher.prioritize_groups(object_groups)
        
        # Stage 3: Context Analysis (if Vision API available)
        scene_context = None
        if self.vision_client and self.config.use_context:
            logger.info("Stage 3: Analyzing scene context...")
            scene_context = self.context_analyzer.analyze_scene(
                image_path, 
                objects,
                self.vision_client
            )
            logger.info(f"Scene context: {scene_context.get('description', 'N/A')[:100]}...")
        
        # Stage 4: Selective Deep Analysis
        api_calls = 0
        if self.vision_client:
            logger.info("Stage 4: Performing selective deep analysis...")
            
            # First, log which objects will be analyzed and which will be skipped
            total_objects = len(objects)
            objects_for_analysis = []
            objects_skipped = []
            
            for group_priority, group in priority_queue:
                if self._needs_vision_analysis(group, scene_context):
                    objects_for_analysis.extend(group)
                else:
                    objects_skipped.extend(group)
            
            logger.info(f"🎯 Vision Analysis Selection: {len(objects_for_analysis)}/{total_objects} objects selected for analysis (ALL OBJECTS)")
            
            if objects_for_analysis:
                analysis_details = []
                for obj in objects_for_analysis:
                    analysis_details.append(f"#{obj.id}({obj.yoloe_class}:{obj.yoloe_confidence:.2f})")
                logger.info(f"📝 Objects TO ANALYZE: {', '.join(analysis_details)}")
            
            if objects_skipped:
                skip_details = []
                for obj in objects_skipped:
                    skip_details.append(f"#{obj.id}({obj.yoloe_class}:{obj.yoloe_confidence:.2f})")
                logger.info(f"⏭️ Objects SKIPPED: {', '.join(skip_details)} (This should be empty now!)")
            
            # Now perform the actual analysis
            for group_priority, group in priority_queue:
                if self._needs_vision_analysis(group, scene_context):
                    if len(group) > 1 and self.config.batch_small_objects:
                        # Batch multiple objects
                        logger.info(f"🔄 Batch analyzing {len(group)} objects: {[obj.id for obj in group]}")
                        self._analyze_object_batch(group, scene_context, image_rgb)
                        api_calls += 1
                    else:
                        # Analyze individually
                        for obj in group:
                            logger.info(f"🔄 Individual analyzing object {obj.id}: {obj.yoloe_class} ({obj.yoloe_confidence:.2f})")
                            self._analyze_single_object(obj, scene_context, image_rgb)
                            api_calls += 1
        
        # Stage 5: Knowledge Synthesis
        logger.info("Stage 5: Synthesizing knowledge...")
        final_results = self.synthesizer.merge_knowledge(
            objects,
            scene_context,
            yoloe_results.get('model_info', {})
        )
        
        # Add statistics
        total_api_calls = api_calls + (1 if scene_context else 0)
        final_results['statistics'] = {
            'total_objects': len(objects),
            'api_calls': total_api_calls,
            'yoloe_only': len([o for o in objects if o.vision_description is None]),
            'vision_enhanced': len([o for o in objects if o.vision_description is not None]),
            'estimated_cost': self._estimate_api_cost(total_api_calls)
        }
        
        logger.info(f"Pipeline complete. Stats: {final_results['statistics']}")
        
        return final_results
    
    def _create_enhanced_objects(self, detections: List[Dict], image: np.ndarray) -> List[EnhancedObject]:
        """Create EnhancedObject instances from YOLOE detections"""
        objects = []
        for i, det in enumerate(detections):
            # Extract cropped image
            x1, y1, x2, y2 = [int(c) for c in det['bbox']]
            cropped = image[y1:y2, x1:x2]
            
            objects.append(EnhancedObject(
                id=i,
                bbox=det['bbox'],
                yoloe_class=det['class_name'],
                yoloe_confidence=det['confidence'],
                cropped_image=cropped
            ))
        return objects
    
    def _needs_vision_analysis(self, group: List[EnhancedObject], context: Optional[Dict]) -> bool:
        """Determine if a group of objects needs Vision API analysis"""
        # ALWAYS analyze every object with GPT Vision
        return True
    
    def _analyze_single_object(self, obj: EnhancedObject, context: Optional[Dict], full_image: np.ndarray):
        """Analyze a single object with Vision API (enhanced with optimization and retry logic)"""
        if not self.vision_client:
            return
            
        try:
            # Optimize cropped image for Vision API
            image_base64 = image_optimizer.optimize_cropped_object(obj.cropped_image)
            
            if not image_base64:
                logger.warning(f"Failed to optimize object {obj.id} image")
                return
            
            # Build context-aware prompt
            prompt = self._build_object_prompt(obj, context)
            
            # Call API with retry logic
            self._call_object_vision_api_with_retry(obj, prompt, image_base64)
            
        except Exception as e:
            logger.error(f"Object {obj.id} analysis failed completely: {e}")
    
    def _call_object_vision_api_with_retry(self, obj: EnhancedObject, prompt: str, image_base64: str):
        """Call Vision API for single object with retry logic"""
        last_exception = None
        failure_reason = "unknown"
        
        # Enhanced logging for debugging
        logger.info(f"🔍 Starting Vision API analysis for object {obj.id} (YOLOE: {obj.yoloe_class}, confidence: {obj.yoloe_confidence:.2f})")
        
        for attempt in range(self.config.max_retries):
            try:
                logger.info(f"📡 Object {obj.id} Vision API attempt {attempt + 1}/{self.config.max_retries}")
                
                # Log request details for debugging
                logger.debug(f"Request details - Model: {self.config.model}, Max tokens: 200, Timeout: {self.config.api_timeout}s")
                
                response = self.vision_client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=200,  # Reduced for concise JSON responses
                    response_format={"type": "json_object"},  # Force JSON output
                    timeout=self.config.api_timeout
                )
                
                # Parse JSON response
                result = response.choices[0].message.content
                logger.debug(f"Raw API response for object {obj.id}: {result}")
                
                try:
                    import json
                    parsed = json.loads(result)
                    obj.vision_description = parsed.get('description', result)
                    obj.context_based_name = parsed.get('object_type', obj.yoloe_class)
                    obj.category = parsed.get('category', 'Object')
                    obj.vision_confidence = 0.9  # High confidence for Vision API
                    logger.info(f"✅ Object {obj.id} SUCCESS: {obj.context_based_name} ({obj.category}) - {obj.vision_description[:50]}...")
                except (json.JSONDecodeError, KeyError) as e:
                    logger.warning(f"Failed to parse JSON response for object {obj.id}, using raw text: {e}")
                    obj.vision_description = result
                    obj.context_based_name = obj.yoloe_class
                    obj.category = 'Object'
                    obj.vision_confidence = 0.7
                    logger.info(f"✅ Object {obj.id} SUCCESS (fallback): {obj.context_based_name} - {obj.vision_description[:50]}...")
                
                return
                
            except (APITimeoutError, APIConnectionError) as e:
                last_exception = e
                failure_reason = "network_timeout"
                logger.warning(f"🌐 Object {obj.id} network/timeout error (attempt {attempt + 1}): {type(e).__name__}: {e}")
                
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logger.info(f"⏱️ Retrying object {obj.id} in {delay}s due to network issue...")
                    time.sleep(delay)
                    
            except RateLimitError as e:
                last_exception = e
                failure_reason = "rate_limit"
                logger.warning(f"🚦 Object {obj.id} RATE LIMITED (attempt {attempt + 1}): {e}")
                
                if attempt < self.config.max_retries - 1:
                    delay = max(30, self.config.retry_delay * (3 ** attempt))
                    logger.info(f"⏱️ Rate limit backoff for object {obj.id}: waiting {delay}s...")
                    time.sleep(delay)
                    
            except Exception as e:
                last_exception = e
                failure_reason = f"api_error_{type(e).__name__}"
                logger.error(f"💥 Object {obj.id} unexpected API error (attempt {attempt + 1}): {type(e).__name__}: {e}")
                
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logger.info(f"⏱️ Retrying object {obj.id} in {delay}s due to API error...")
                    time.sleep(delay)
        
        # All retries failed - set fallback description to track the failure
        logger.error(f"❌ Object {obj.id} PERMANENTLY FAILED after {self.config.max_retries} attempts. Reason: {failure_reason}. Error: {last_exception}")
        
        # Set a fallback description to indicate the failure reason
        obj.vision_description = f"[API Failed: {failure_reason}]"
        obj.context_based_name = obj.yoloe_class
        obj.category = 'Object'
        obj.vision_confidence = 0.1  # Very low confidence for failed calls
    
    def _analyze_object_batch(self, objects: List[EnhancedObject], context: Optional[Dict], full_image: np.ndarray):
        """Analyze multiple objects in a single Vision API call (enhanced with optimization)"""
        if not self.vision_client:
            return
            
        try:
            # Create optimized grid image
            object_images = [obj.cropped_image for obj in objects]
            image_base64 = image_optimizer.create_optimized_grid(object_images)
            
            if not image_base64:
                logger.warning(f"Failed to create optimized grid for {len(objects)} objects")
                return
            
            # Build batch prompt
            prompt = self._build_batch_prompt(objects, context)
            
            # Call API with retry logic
            self._call_batch_vision_api_with_retry(objects, prompt, image_base64)
            
        except Exception as e:
            logger.error(f"Batch analysis for {len(objects)} objects failed completely: {e}")
    
    def _call_batch_vision_api_with_retry(self, objects: List[EnhancedObject], prompt: str, image_base64: str):
        """Call Vision API for batch objects with retry logic"""
        last_exception = None
        failure_reason = "unknown"
        object_ids = [obj.id for obj in objects]
        
        # Enhanced logging for batch processing
        logger.info(f"🔍 Starting BATCH Vision API analysis for objects {object_ids}")
        
        for attempt in range(self.config.max_retries):
            try:
                logger.info(f"📡 Batch {object_ids} Vision API attempt {attempt + 1}/{self.config.max_retries}")
                
                response = self.vision_client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=200 * len(objects),  # Reduced for concise JSON responses
                    response_format={"type": "json_object"},  # Ensure JSON response
                    timeout=self.config.api_timeout
                )
                
                # Parse batch response
                result = response.choices[0].message.content
                logger.debug(f"Raw batch API response: {result}")
                
                self._parse_batch_response(result, objects)
                
                logger.info(f"✅ Batch {object_ids} SUCCESS: All objects processed")
                return
                
            except (APITimeoutError, APIConnectionError) as e:
                last_exception = e
                failure_reason = "network_timeout"
                logger.warning(f"🌐 Batch {object_ids} network/timeout error (attempt {attempt + 1}): {type(e).__name__}: {e}")
                
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logger.info(f"⏱️ Retrying batch {object_ids} in {delay}s due to network issue...")
                    time.sleep(delay)
                    
            except RateLimitError as e:
                last_exception = e
                failure_reason = "rate_limit"
                logger.warning(f"🚦 Batch {object_ids} RATE LIMITED (attempt {attempt + 1}): {e}")
                
                if attempt < self.config.max_retries - 1:
                    delay = max(60, self.config.retry_delay * (3 ** attempt))
                    logger.info(f"⏱️ Rate limit backoff for batch {object_ids}: waiting {delay}s...")
                    time.sleep(delay)
                    
            except Exception as e:
                last_exception = e
                failure_reason = f"api_error_{type(e).__name__}"
                logger.error(f"💥 Batch {object_ids} unexpected API error (attempt {attempt + 1}): {type(e).__name__}: {e}")
                
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_delay * (2 ** attempt)
                    logger.info(f"⏱️ Retrying batch {object_ids} in {delay}s due to API error...")
                    time.sleep(delay)
        
        # All retries failed - set fallback descriptions for all objects in the batch
        logger.error(f"❌ Batch {object_ids} PERMANENTLY FAILED after {self.config.max_retries} attempts. Reason: {failure_reason}. Error: {last_exception}")
        
        # Set fallback descriptions for all objects in the failed batch
        for obj in objects:
            obj.vision_description = f"[Batch API Failed: {failure_reason}]"
            obj.context_based_name = obj.yoloe_class
            obj.category = 'Object'
            obj.vision_confidence = 0.1  # Very low confidence for failed calls
        
        logger.error(f"All {self.config.max_retries} attempts failed for batch {object_ids}. Last error: {last_exception}")
    
    def _build_object_prompt(self, obj: EnhancedObject, context: Optional[Dict]) -> str:
        """Build context-rich prompt for object identification"""
        scene_context = ""
        if context:
            # Build comprehensive scene context
            context_parts = []
            
            # Scene type and description
            if context.get('scene_type'):
                context_parts.append(f"Scene: {context['scene_type']}")
            if context.get('description'):
                context_parts.append(f"Setting: {context['description']}")
            
            # Spatial context - find object's region
            spatial_regions = context.get('spatial_regions', {})
            object_region = None
            for region, obj_ids in spatial_regions.items():
                if obj.id in obj_ids:
                    object_region = region.replace('_', ' ')
                    context_parts.append(f"Position: {object_region} of scene")
                    break
            
            # Key relationships and context clues
            relationships = context.get('relationships', [])
            relevant_relationships = [r for r in relationships if f"#{obj.id+1}" in r]
            if relevant_relationships:
                context_parts.append(f"Context: {relevant_relationships[0]}")
            
            if context_parts:
                scene_context = f" {' | '.join(context_parts)}"
        
        prompt = f"""Identify this object with full scene understanding. YOLOE detected: '{obj.yoloe_class}' ({obj.yoloe_confidence:.0%} confidence).{scene_context}

Return JSON with exactly 3 fields:
- object_type: specific item name (e.g. "MacBook Pro", "Office Chair", "Coffee Mug")
- category: broad category (e.g. "Electronics", "Furniture", "Kitchenware") 
- description: brief 1-2 sentence description focusing on key visual features

Format as valid JSON only."""
        
        return prompt
    
    def _build_batch_prompt(self, objects: List[EnhancedObject], context: Optional[Dict]) -> str:
        """Build context-rich batch prompt for object identification"""
        scene_context = ""
        if context:
            # Build comprehensive scene context
            context_parts = []
            
            # Scene type and description
            if context.get('scene_type'):
                context_parts.append(f"Scene: {context['scene_type']}")
            if context.get('description'):
                context_parts.append(f"Setting: {context['description']}")
            
            # Add key context clues for batch analysis
            context_clues = context.get('context_clues', [])
            if context_clues:
                context_parts.append(f"Key details: {context_clues[0]}")
            
            if context_parts:
                scene_context = f" {' | '.join(context_parts)}"
        
        prompt = f"""Identify these {len(objects)} objects in the grid (numbered left-to-right, top-to-bottom) with full scene understanding.{scene_context}

For each object, return JSON with:
- object_type: specific item name
- category: broad category  
- description: brief 1-2 sentence description

YOLOE detections: {', '.join([f'{i+1}: {obj.yoloe_class}' for i, obj in enumerate(objects)])}

Return as JSON object with 'objects' array: {{"objects": [{{"object_type": "...", "category": "...", "description": "..."}}, ...]}}"""
        
        return prompt
    
    def _parse_batch_response(self, response: str, objects: List[EnhancedObject]):
        """Parse Vision API batch JSON response and update objects"""
        try:
            import json
            parsed = json.loads(response)
            
            # Handle new wrapper format: {"objects": [...]}
            if isinstance(parsed, dict) and 'objects' in parsed:
                object_array = parsed['objects']
                for i, obj in enumerate(objects):
                    if i < len(object_array):
                        item = object_array[i]
                        obj.vision_description = item.get('description', 'No description provided')
                        obj.context_based_name = item.get('object_type', obj.yoloe_class)  
                        obj.category = item.get('category', 'Object')
                        obj.vision_confidence = 0.9
                        logger.debug(f"✅ Batch parsed object {obj.id}: {item}")
                    else:
                        logger.warning(f"Object {obj.id} not found in batch response array")
            
            # Handle legacy array response
            elif isinstance(parsed, list):
                for i, obj in enumerate(objects):
                    if i < len(parsed):
                        item = parsed[i]
                        obj.vision_description = item.get('description', 'No description provided')
                        obj.context_based_name = item.get('object_type', obj.yoloe_class)  
                        obj.category = item.get('category', 'Object')
                        obj.vision_confidence = 0.9
                        logger.debug(f"✅ Batch parsed object {obj.id}: {item}")
                        
            # Handle single object response (should not happen with new format)
            else:
                logger.warning(f"Unexpected response format. Raw response: {response[:200]}...")
                if len(objects) > 0:
                    obj = objects[0]
                    obj.vision_description = parsed.get('description', "Failed to parse batch response")
                    obj.context_based_name = parsed.get('object_type', obj.yoloe_class)
                    obj.category = parsed.get('category', 'Object')
                    obj.vision_confidence = 0.9
                    
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            logger.warning(f"Failed to parse batch JSON response, using fallback parsing: {e}")
            logger.debug(f"Raw response that failed to parse: {response}")
            # Fallback to old text parsing
            lines = response.split('\n')
            for i, obj in enumerate(objects):
                for line in lines:
                    if f"object {i+1}" in line.lower() or f"[{i+1}]" in line:
                        obj.vision_description = line.split(':', 1)[-1].strip() if ':' in line else line
                        obj.context_based_name = obj.yoloe_class
                        obj.category = 'Object'
                        obj.vision_confidence = 0.7
                        break
    
    def _estimate_api_cost(self, api_calls: int) -> float:
        """Estimate API cost based on number of calls"""
        # Rough estimates - adjust based on actual pricing
        cost_per_call = 0.01  # $0.01 per call for GPT-4V mini
        return api_calls * cost_per_call