"""
Context Analyzer - Understands overall scene context for better object recognition
Enhanced with timeout handling, retry logic, and image optimization
"""

import base64
import logging
import time
from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import io
from openai import APITimeoutError, RateLimitError, APIConnectionError
from ..utils.image_optimizer import image_optimizer

logger = logging.getLogger(__name__)


class ContextAnalyzer:
    """
    Analyzes the overall scene context to improve individual object recognition.
    
    This provides crucial context that helps identify ambiguous objects.
    For example, knowing we're in a kitchen helps identify that a metal object
    on the counter is likely a toaster rather than a radio.
    """
    
    def __init__(self, config):
        self.config = config
        self.context_cache = {}
        self.timeout = getattr(config, 'api_timeout', 30)  # 30 second timeout
        self.max_retries = getattr(config, 'max_retries', 3)
        self.retry_delay = getattr(config, 'retry_delay', 2)  # Base delay in seconds
        
    def analyze_scene(self, image_path: str, objects: List[Any], vision_client) -> Dict[str, Any]:
        """
        Analyze the overall scene with annotated bounding boxes
        Enhanced with timeout handling, retry logic, and image optimization
        
        Args:
            image_path: Path to original image
            objects: List of detected objects
            vision_client: OpenAI client for Vision API
            
        Returns:
            Scene context including:
            - description: Overall scene description
            - activity: What's happening in the scene
            - regions: Spatial regions and their purposes
            - relationships: Key object relationships
        """
        logger.info(f"Analyzing scene context for {len(objects)} objects...")
        
        # Skip scene analysis for very large scenes to avoid timeouts
        if len(objects) > 50:
            logger.info(f"Skipping scene context for {len(objects)} objects (too many for reliable API processing)")
            return self._get_fallback_context(objects)
        
        try:
            # Create and optimize annotated image
            annotated_image = self._create_annotated_image(image_path, objects)
            image_base64 = self._optimize_scene_image(annotated_image)
            
            if not image_base64:
                logger.warning("Image optimization failed, using fallback context")
                return self._get_fallback_context(objects)
            
            # Build scene analysis prompt
            prompt = self._build_scene_prompt(len(objects))
            
            # Attempt API call with retry logic
            context = self._call_vision_api_with_retry(vision_client, prompt, image_base64)
            
            # Add spatial analysis
            context['spatial_regions'] = self._analyze_spatial_regions(objects)
            
            # Cache successful result
            self.context_cache[image_path] = context
            
            logger.info(f"✅ Scene analysis completed: {context.get('scene_type', 'unknown')}")
            return context
            
        except Exception as e:
            logger.error(f"Scene analysis failed completely: {e}")
            return self._get_fallback_context(objects)
    
    def _create_annotated_image(self, image_path: str, objects: List[Any]) -> np.ndarray:
        """Create image with bounding boxes and object numbers"""
        image = cv2.imread(image_path)
        annotated = image.copy()
        
        # Define colors for different confidence levels
        def get_color(confidence):
            if confidence > 0.8:
                return (0, 255, 0)  # Green for high confidence
            elif confidence > 0.5:
                return (0, 165, 255)  # Orange for medium
            else:
                return (0, 0, 255)  # Red for low
        
        # Draw bounding boxes and labels
        for i, obj in enumerate(objects):
            x1, y1, x2, y2 = [int(c) for c in obj.bbox]
            color = get_color(obj.yoloe_confidence)
            
            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with number
            label = f"#{i+1}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1-25), (x1+label_size[0]+10, y1), color, -1)
            cv2.putText(annotated, label, (x1+5, y1-8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return annotated
    
    def _optimize_scene_image(self, annotated_image: np.ndarray) -> str:
        """
        Optimize annotated scene image for Vision API
        
        Args:
            annotated_image: Annotated image as numpy array
            
        Returns:
            Base64 encoded optimized image, or empty string if failed
        """
        try:
            # Convert BGR to RGB for PIL
            rgb_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            
            # Use image optimizer to reduce size
            optimized_base64 = image_optimizer.optimize_for_vision_api(rgb_image)
            
            logger.debug(f"Scene image optimized for Vision API")
            return optimized_base64
            
        except Exception as e:
            logger.error(f"Scene image optimization failed: {e}")
            return ""
    
    def _call_vision_api_with_retry(self, vision_client, prompt: str, image_base64: str) -> Dict[str, Any]:
        """
        Call Vision API with retry logic and timeout handling
        
        Args:
            vision_client: OpenAI client
            prompt: Analysis prompt
            image_base64: Base64 encoded image
            
        Returns:
            Parsed scene context
        """
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Vision API attempt {attempt + 1}/{self.max_retries}")
                
                # Make API call with timeout
                response = vision_client.chat.completions.create(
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
                    max_tokens=1000,
                    timeout=self.timeout
                )
                
                # Parse and return response
                raw_response = response.choices[0].message.content
                context = self._parse_scene_response(raw_response)
                
                logger.info(f"✅ Vision API call succeeded on attempt {attempt + 1}")
                return context
                
            except (APITimeoutError, APIConnectionError) as e:
                last_exception = e
                logger.warning(f"Vision API timeout/connection error (attempt {attempt + 1}): {e}")
                
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    logger.info(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
                    
            except RateLimitError as e:
                last_exception = e
                logger.warning(f"Vision API rate limit hit (attempt {attempt + 1}): {e}")
                
                if attempt < self.max_retries - 1:
                    # Longer delay for rate limits
                    delay = max(60, self.retry_delay * (3 ** attempt))
                    logger.info(f"Rate limited, waiting {delay} seconds...")
                    time.sleep(delay)
                    
            except Exception as e:
                last_exception = e
                logger.error(f"Vision API error (attempt {attempt + 1}): {e}")
                
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    time.sleep(delay)
        
        # All attempts failed
        logger.error(f"All {self.max_retries} Vision API attempts failed. Last error: {last_exception}")
        raise last_exception or Exception("Unknown Vision API failure")
    
    def _build_scene_prompt(self, num_objects: int) -> str:
        """Build prompt for scene analysis"""
        prompt = f"""Analyze this scene with {num_objects} detected objects (marked with colored boxes).

Provide a comprehensive analysis including:

1. SCENE TYPE: What kind of space is this? (e.g., kitchen, living room, office)

2. DESCRIPTION: Describe the overall scene in 2-3 sentences.

3. MAIN ACTIVITY: What activity or purpose does this space serve?

4. KEY REGIONS: Identify main functional areas (e.g., cooking area, dining area)

5. OBJECT RELATIONSHIPS: Note important relationships between numbered objects
   - Which objects are grouped together?
   - Which objects interact with each other?
   - What is the spatial hierarchy?

6. CONTEXT CLUES: What environmental details help identify ambiguous objects?

7. NOTABLE PATTERNS: Any recurring themes, styles, or organizational patterns?

Focus on information that would help identify individual objects more accurately."""
        
        return prompt
    
    def _parse_scene_response(self, response: str) -> Dict[str, Any]:
        """Parse the scene analysis response into structured data"""
        context = {
            'raw_response': response,
            'scene_type': 'unknown',
            'description': '',
            'activity': '',
            'regions': [],
            'relationships': [],
            'context_clues': [],
            'patterns': []
        }
        
        lines = response.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Detect sections
            if 'SCENE TYPE:' in line.upper():
                context['scene_type'] = line.split(':', 1)[-1].strip().lower()
            elif 'DESCRIPTION:' in line.upper():
                current_section = 'description'
                context['description'] = line.split(':', 1)[-1].strip()
            elif 'ACTIVITY:' in line.upper():
                current_section = 'activity'
                context['activity'] = line.split(':', 1)[-1].strip()
            elif 'REGIONS:' in line.upper():
                current_section = 'regions'
            elif 'RELATIONSHIPS:' in line.upper():
                current_section = 'relationships'
            elif 'CONTEXT CLUES:' in line.upper():
                current_section = 'context_clues'
            elif 'PATTERNS:' in line.upper():
                current_section = 'patterns'
            elif current_section and line.startswith('-'):
                # Add to current section list
                if current_section in ['regions', 'relationships', 'context_clues', 'patterns']:
                    context[current_section].append(line[1:].strip())
            elif current_section == 'description' and not any(key in line.upper() for key in ['TYPE:', 'ACTIVITY:', 'REGIONS:', 'RELATIONSHIPS:', 'CLUES:', 'PATTERNS:']):
                # Continue description
                context['description'] += ' ' + line
        
        return context
    
    def _analyze_spatial_regions(self, objects: List[Any]) -> Dict[str, List[int]]:
        """Analyze spatial regions based on object positions"""
        if not objects:
            return {}
            
        # Get image bounds from first object (assuming all from same image)
        regions = {
            'top_left': [],
            'top_center': [],
            'top_right': [],
            'middle_left': [],
            'middle_center': [],
            'middle_right': [],
            'bottom_left': [],
            'bottom_center': [],
            'bottom_right': []
        }
        
        # Find image bounds (approximate from objects)
        all_x2 = max(obj.bbox[2] for obj in objects)
        all_y2 = max(obj.bbox[3] for obj in objects)
        
        third_x = all_x2 / 3
        third_y = all_y2 / 3
        
        for obj in objects:
            # Get object center
            cx = (obj.bbox[0] + obj.bbox[2]) / 2
            cy = (obj.bbox[1] + obj.bbox[3]) / 2
            
            # Determine region
            if cx < third_x:
                x_region = 'left'
            elif cx < 2 * third_x:
                x_region = 'center'
            else:
                x_region = 'right'
                
            if cy < third_y:
                y_region = 'top'
            elif cy < 2 * third_y:
                y_region = 'middle'
            else:
                y_region = 'bottom'
            
            region_key = f"{y_region}_{x_region}"
            regions[region_key].append(obj.id)
        
        # Remove empty regions
        return {k: v for k, v in regions.items() if v}
    
    def _get_fallback_context(self, objects: List[Any]) -> Dict[str, Any]:
        """Provide basic context when Vision API is unavailable"""
        return {
            'scene_type': 'unknown',
            'description': f'Scene with {len(objects)} detected objects',
            'activity': 'unknown',
            'regions': [],
            'relationships': [],
            'context_clues': [],
            'patterns': [],
            'spatial_regions': self._analyze_spatial_regions(objects)
        }
    
    def get_object_context(self, obj_id: int, full_context: Dict[str, Any]) -> Dict[str, Any]:
        """Get specific context for a single object"""
        obj_context = {
            'scene_type': full_context.get('scene_type', 'unknown'),
            'nearby_objects': [],
            'region': None,
            'relationships': []
        }
        
        # Find which region this object is in
        for region, obj_ids in full_context.get('spatial_regions', {}).items():
            if obj_id in obj_ids:
                obj_context['region'] = region
                obj_context['nearby_objects'] = [oid for oid in obj_ids if oid != obj_id]
                break
        
        # Extract relevant relationships
        for relationship in full_context.get('relationships', []):
            if f"#{obj_id+1}" in relationship or f"object {obj_id+1}" in relationship.lower():
                obj_context['relationships'].append(relationship)
        
        return obj_context