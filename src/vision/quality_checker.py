"""
Quality Checker - Filters out meaningless objects using GPT Vision
Evaluates whether detected objects are useful standalone items vs decorative elements/shadows
"""

import json
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from openai import APITimeoutError, RateLimitError, APIConnectionError

from ..utils.image_optimizer import image_optimizer

logger = logging.getLogger(__name__)


@dataclass
class QualityScore:
    """Quality assessment result for an object"""
    is_useful: bool
    quality_score: float  # 0.0 - 1.0
    reason: str
    confidence: float = 0.0


class ObjectQualityChecker:
    """
    Evaluates detected objects for usefulness and quality
    
    Filters out:
    - Shadows and reflections
    - Decorative patterns and textures
    - Partial objects at image edges
    - Background elements
    - Non-meaningful visual artifacts
    
    Keeps:
    - Complete, standalone objects
    - Items useful for inventory/cataloging
    - Recognizable functional items
    """
    
    def __init__(self, config):
        self.config = config
        self.vision_client = None
        self.quality_cache = {}  # Cache results to avoid re-evaluation
        
        # Quality filtering thresholds
        self.quality_threshold = getattr(config, 'quality_threshold', 0.7)
        self.batch_quality_check = getattr(config, 'batch_quality_check', True)
        self.max_quality_batch_size = getattr(config, 'max_quality_batch_size', 6)
        
        # Initialize OpenAI client if available
        if hasattr(config, 'api_key') and config.api_key:
            from openai import OpenAI
            self.vision_client = OpenAI(
                api_key=config.api_key,
                timeout=getattr(config, 'api_timeout', 30)
            )
        
    def filter_quality_objects(self, objects: List[Any], scene_context: Optional[Dict] = None) -> Tuple[List[Any], Dict[str, Any]]:
        """
        Filter objects based on quality assessment
        
        Args:
            objects: List of EnhancedObject instances
            scene_context: Scene understanding context
            
        Returns:
            Tuple of (filtered_objects, quality_stats)
        """
        if not self.vision_client:
            logger.info("Quality checker disabled (no API key)")
            return objects, {'filtered': 0, 'kept': len(objects), 'api_calls': 0}
        
        logger.info(f"🔍 Quality checking {len(objects)} objects...")
        
        # Group objects for batch processing
        if self.batch_quality_check and len(objects) > 1:
            filtered_objects, stats = self._batch_quality_check(objects, scene_context)
        else:
            filtered_objects, stats = self._individual_quality_check(objects, scene_context)
        
        logger.info(f"✅ Quality filter: {stats['kept']}/{len(objects)} objects kept, {stats['filtered']} filtered out")
        return filtered_objects, stats
    
    def _batch_quality_check(self, objects: List[Any], scene_context: Optional[Dict]) -> Tuple[List[Any], Dict[str, Any]]:
        """Process multiple objects in batches for efficiency"""
        filtered_objects = []
        total_api_calls = 0
        total_filtered = 0
        
        # Process in batches
        for i in range(0, len(objects), self.max_quality_batch_size):
            batch = objects[i:i + self.max_quality_batch_size]
            
            try:
                logger.info(f"🔍 Quality checking batch {i//self.max_quality_batch_size + 1}: {len(batch)} objects")
                
                # Create batch evaluation
                batch_results = self._evaluate_object_batch_quality(batch, scene_context)
                total_api_calls += 1
                
                # Filter based on quality scores
                for obj, quality in zip(batch, batch_results):
                    if quality.quality_score >= self.quality_threshold and quality.is_useful:
                        # Add quality info to object
                        obj.quality_score = quality.quality_score
                        obj.quality_reason = quality.reason
                        obj.is_useful = quality.is_useful
                        filtered_objects.append(obj)
                    else:
                        total_filtered += 1
                        logger.debug(f"🗑️ Filtered object {obj.id}: {quality.reason} (score: {quality.quality_score:.2f})")
                        
            except Exception as e:
                logger.warning(f"Batch quality check failed, keeping all objects: {e}")
                # Fallback: keep all objects in this batch
                for obj in batch:
                    obj.quality_score = 0.5  # Neutral score
                    obj.quality_reason = "Quality check failed"
                    obj.is_useful = True
                    filtered_objects.extend(batch)
        
        return filtered_objects, {
            'kept': len(filtered_objects),
            'filtered': total_filtered,
            'api_calls': total_api_calls,
            'total_original': len(objects)
        }
    
    def _individual_quality_check(self, objects: List[Any], scene_context: Optional[Dict]) -> Tuple[List[Any], Dict[str, Any]]:
        """Process objects individually"""
        filtered_objects = []
        total_api_calls = 0
        total_filtered = 0
        
        for obj in objects:
            try:
                quality = self._evaluate_single_object_quality(obj, scene_context)
                total_api_calls += 1
                
                if quality.quality_score >= self.quality_threshold and quality.is_useful:
                    obj.quality_score = quality.quality_score
                    obj.quality_reason = quality.reason
                    obj.is_useful = quality.is_useful
                    filtered_objects.append(obj)
                else:
                    total_filtered += 1
                    logger.debug(f"🗑️ Filtered object {obj.id}: {quality.reason} (score: {quality.quality_score:.2f})")
                    
            except Exception as e:
                logger.warning(f"Quality check failed for object {obj.id}, keeping: {e}")
                # Fallback: keep object
                obj.quality_score = 0.5
                obj.quality_reason = "Quality check failed"
                obj.is_useful = True
                filtered_objects.append(obj)
        
        return filtered_objects, {
            'kept': len(filtered_objects),
            'filtered': total_filtered,
            'api_calls': total_api_calls,
            'total_original': len(objects)
        }
    
    def _evaluate_single_object_quality(self, obj: Any, scene_context: Optional[Dict]) -> QualityScore:
        """Evaluate single object quality using GPT Vision"""
        
        # Create optimized image for API
        image_base64 = image_optimizer.optimize_cropped_object(obj.cropped_image)
        if not image_base64:
            return QualityScore(is_useful=True, quality_score=0.5, reason="Image optimization failed")
        
        # Build context-aware prompt
        prompt = self._build_quality_prompt(obj, scene_context)
        
        # Call API with retry logic
        return self._call_quality_api_with_retry(prompt, image_base64, obj.id)
    
    def _evaluate_object_batch_quality(self, objects: List[Any], scene_context: Optional[Dict]) -> List[QualityScore]:
        """Evaluate batch of objects for quality"""
        
        # Create grid image
        object_images = [obj.cropped_image for obj in objects]
        image_base64 = image_optimizer.create_optimized_grid(object_images)
        if not image_base64:
            # Fallback to individual processing
            return [QualityScore(is_useful=True, quality_score=0.5, reason="Grid creation failed") for _ in objects]
        
        # Build batch prompt
        prompt = self._build_batch_quality_prompt(objects, scene_context)
        
        # Call API
        try:
            raw_response = self._call_batch_quality_api(prompt, image_base64)
            return self._parse_batch_quality_response(raw_response, objects)
        except Exception as e:
            logger.warning(f"Batch quality API failed: {e}")
            return [QualityScore(is_useful=True, quality_score=0.5, reason="API call failed") for _ in objects]
    
    def _build_quality_prompt(self, obj: Any, scene_context: Optional[Dict]) -> str:
        """Build quality assessment prompt for single object"""
        
        # Add scene context if available
        context_info = ""
        if scene_context:
            scene_type = scene_context.get('scene_type', 'unknown')
            scene_desc = scene_context.get('description', '')[:100]
            context_info = f"\nSCENE: {scene_type} - {scene_desc}"
        
        prompt = f"""Evaluate this cropped object for usefulness in object detection/inventory:

CRITERIA - Is this a meaningful standalone object?
✓ Complete, functional items (furniture, appliances, tools, electronics, books, etc.)
✓ Items useful for inventory, cataloging, or practical purposes  
✓ Clearly distinguishable objects a human would recognize
✗ Shadows, reflections, wall textures, decorative patterns
✗ Partial objects cut off at image edges
✗ Abstract shapes, artistic elements, or background features

DETECTION: YOLOE detected '{obj.yoloe_class}' with {obj.yoloe_confidence:.1%} confidence{context_info}

Return JSON only:
{{
  "is_useful": true/false,
  "quality_score": 0.0-1.0,
  "reason": "brief explanation why useful/not useful"
}}

Examples:
- Complete chair: {{"is_useful": true, "quality_score": 0.9, "reason": "Complete functional furniture"}}
- Plant shadow: {{"is_useful": false, "quality_score": 0.2, "reason": "Decorative shadow, not standalone object"}}"""

        return prompt
    
    def _build_batch_quality_prompt(self, objects: List[Any], scene_context: Optional[Dict]) -> str:
        """Build quality assessment prompt for batch of objects"""
        
        context_info = ""
        if scene_context:
            scene_type = scene_context.get('scene_type', 'unknown')
            scene_desc = scene_context.get('description', '')[:100]
            context_info = f"\nSCENE: {scene_type} - {scene_desc}"
        
        # Build detection info
        detections = []
        for i, obj in enumerate(objects):
            detections.append(f"{i+1}: {obj.yoloe_class} ({obj.yoloe_confidence:.1%})")
        
        prompt = f"""Evaluate these {len(objects)} objects (numbered left-to-right, top-to-bottom) for usefulness:

CRITERIA - Are these meaningful standalone objects?
✓ Complete functional items (furniture, appliances, tools, electronics, books)
✓ Items useful for inventory/cataloging
✗ Shadows, reflections, textures, decorative patterns, partial objects

DETECTIONS: {', '.join(detections)}{context_info}

Return JSON array with {len(objects)} entries:
[
  {{"is_useful": true/false, "quality_score": 0.0-1.0, "reason": "explanation"}},
  {{"is_useful": true/false, "quality_score": 0.0-1.0, "reason": "explanation"}},
  ...
]"""

        return prompt
    
    def _call_quality_api_with_retry(self, prompt: str, image_base64: str, obj_id: int) -> QualityScore:
        """Call Vision API for quality check with retry logic"""
        
        for attempt in range(self.config.max_retries):
            try:
                response = self.vision_client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                                }
                            ]
                        }
                    ],
                    max_tokens=150,
                    response_format={"type": "json_object"},
                    timeout=self.config.api_timeout
                )
                
                # Parse response
                result = response.choices[0].message.content
                parsed = json.loads(result)
                
                return QualityScore(
                    is_useful=parsed.get('is_useful', True),
                    quality_score=float(parsed.get('quality_score', 0.5)),
                    reason=parsed.get('reason', 'Quality assessment completed')
                )
                
            except (APITimeoutError, APIConnectionError) as e:
                if attempt < self.config.max_retries - 1:
                    delay = self.config.retry_delay * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise e
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                logger.warning(f"Failed to parse quality response for object {obj_id}: {e}")
                return QualityScore(is_useful=True, quality_score=0.5, reason="Parse error")
            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_delay)
                    continue
                raise e
        
        # Fallback if all attempts fail
        return QualityScore(is_useful=True, quality_score=0.5, reason="API calls failed")
    
    def _call_batch_quality_api(self, prompt: str, image_base64: str) -> str:
        """Call Vision API for batch quality assessment"""
        
        response = self.vision_client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                        }
                    ]
                }
            ],
            max_tokens=150 * 6,  # More tokens for batch
            response_format={"type": "json_object"},
            timeout=self.config.api_timeout
        )
        
        return response.choices[0].message.content
    
    def _parse_batch_quality_response(self, response: str, objects: List[Any]) -> List[QualityScore]:
        """Parse batch quality response"""
        
        try:
            parsed = json.loads(response)
            results = []
            
            # Handle array response
            if isinstance(parsed, list):
                for i, obj in enumerate(objects):
                    if i < len(parsed):
                        item = parsed[i]
                        results.append(QualityScore(
                            is_useful=item.get('is_useful', True),
                            quality_score=float(item.get('quality_score', 0.5)),
                            reason=item.get('reason', 'Batch quality check')
                        ))
                    else:
                        # Fallback for missing entries
                        results.append(QualityScore(is_useful=True, quality_score=0.5, reason="Missing in batch response"))
            else:
                # Handle single object response format
                logger.warning("Expected array response for batch, got object format")
                results = [QualityScore(is_useful=True, quality_score=0.5, reason="Unexpected response format") for _ in objects]
            
            return results
            
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.warning(f"Failed to parse batch quality response: {e}")
            return [QualityScore(is_useful=True, quality_score=0.5, reason="Parse error") for _ in objects]