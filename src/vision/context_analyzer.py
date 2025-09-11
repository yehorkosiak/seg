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
        """Parse the scene analysis response with robust fallback strategies"""
        import logging
        logger = logging.getLogger(__name__)
        
        # Log the actual response for debugging
        logger.info(f"🔍 RAW GPT SCENE RESPONSE: {response[:500]}...")
        
        context = {
            'raw_response': response,
            'scene_type': 'unknown',
            'description': '',
            'activity': '',
            'regions': [],
            'relationships': [],
            'context_clues': [],
            'patterns': [],
            'parsing_method': 'unknown'
        }
        
        # Strategy 1: Try formal structured parsing
        context_formal = self._parse_formal_structure(response)
        if self._is_valid_context(context_formal):
            context.update(context_formal)
            context['parsing_method'] = 'formal_structure'
            logger.info(f"✅ SCENE PARSING: Formal structure successful - {context_formal['scene_type']}")
            return context
        
        # Strategy 2: Try flexible keyword extraction
        context_flexible = self._parse_flexible_keywords(response)
        if self._is_valid_context(context_flexible):
            context.update(context_flexible)
            context['parsing_method'] = 'flexible_keywords'
            logger.info(f"✅ SCENE PARSING: Flexible keywords successful - {context_flexible['scene_type']}")
            return context
        
        # Strategy 3: Try AI-assisted inference
        context_inference = self._infer_scene_context(response)
        if self._is_valid_context(context_inference):
            context.update(context_inference)
            context['parsing_method'] = 'ai_inference'
            logger.info(f"✅ SCENE PARSING: AI inference successful - {context_inference['scene_type']}")
            return context
        
        # Strategy 4: Last resort - use response content analysis
        context_content = self._analyze_response_content(response)
        context.update(context_content)
        context['parsing_method'] = 'content_analysis'
        logger.warning(f"⚠️  SCENE PARSING: Using content analysis fallback - {context_content['scene_type']}")
        
        return context
    
    def _parse_formal_structure(self, response: str) -> Dict[str, Any]:
        """Original structured parsing approach"""
        context = {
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
                
            # Detect sections with more flexible matching
            if any(pattern in line.upper() for pattern in ['SCENE TYPE:', 'TYPE:', 'SPACE TYPE:']):
                extracted = line.split(':', 1)[-1].strip().lower()
                if extracted:
                    context['scene_type'] = extracted
                    
            elif any(pattern in line.upper() for pattern in ['DESCRIPTION:', 'SCENE DESCRIPTION:', 'OVERVIEW:']):
                current_section = 'description'
                extracted = line.split(':', 1)[-1].strip()
                if extracted:
                    context['description'] = extracted
                    
            elif any(pattern in line.upper() for pattern in ['ACTIVITY:', 'MAIN ACTIVITY:', 'PRIMARY ACTIVITY:']):
                current_section = 'activity'
                extracted = line.split(':', 1)[-1].strip()
                if extracted:
                    context['activity'] = extracted
                    
            elif 'REGIONS:' in line.upper():
                current_section = 'regions'
            elif 'RELATIONSHIPS:' in line.upper():
                current_section = 'relationships'
            elif 'CONTEXT CLUES:' in line.upper() or 'CLUES:' in line.upper():
                current_section = 'context_clues'
            elif 'PATTERNS:' in line.upper():
                current_section = 'patterns'
            elif current_section and (line.startswith('-') or line.startswith('•')):
                # Add to current section list
                if current_section in ['regions', 'relationships', 'context_clues', 'patterns']:
                    clean_line = line.lstrip('-•').strip()
                    if clean_line:
                        context[current_section].append(clean_line)
            elif current_section == 'description' and not any(key in line.upper() for key in ['TYPE:', 'ACTIVITY:', 'REGIONS:', 'RELATIONSHIPS:', 'CLUES:', 'PATTERNS:']):
                # Continue description
                context['description'] += ' ' + line
        
        return context
    
    def _parse_flexible_keywords(self, response: str) -> Dict[str, Any]:
        """Flexible keyword-based parsing"""
        context = {
            'scene_type': 'unknown',
            'description': '',
            'activity': '',
            'regions': [],
            'relationships': [],
            'context_clues': [],
            'patterns': []
        }
        
        response_lower = response.lower()
        
        # Scene type detection with common spaces
        scene_keywords = {
            'kitchen': ['kitchen', 'cooking', 'culinary', 'food prep', 'appliances', 'counter', 'stove', 'refrigerator'],
            'living room': ['living room', 'lounge', 'sofa', 'couch', 'entertainment', 'television', 'tv'],
            'bedroom': ['bedroom', 'bed', 'sleeping', 'nightstand', 'dresser', 'wardrobe'],
            'bathroom': ['bathroom', 'toilet', 'shower', 'sink', 'bathtub', 'mirror'],
            'office': ['office', 'desk', 'computer', 'workspace', 'meeting', 'conference'],
            'dining room': ['dining', 'table', 'chairs', 'eating', 'meal'],
            'garage': ['garage', 'car', 'tools', 'storage', 'workshop'],
            'outdoor': ['outdoor', 'garden', 'patio', 'backyard', 'deck', 'lawn'],
        }
        
        # Find most likely scene type
        best_scene = 'unknown'
        best_score = 0
        for scene, keywords in scene_keywords.items():
            score = sum(1 for keyword in keywords if keyword in response_lower)
            if score > best_score:
                best_score = score
                best_scene = scene
        
        if best_score > 0:
            context['scene_type'] = best_scene
        
        # Extract description from first few sentences
        sentences = [s.strip() for s in response.split('.') if len(s.strip()) > 20]
        if sentences:
            context['description'] = '. '.join(sentences[:2]) + '.'
        
        # Infer activity from scene type
        activity_map = {
            'kitchen': 'cooking and food preparation',
            'living room': 'relaxation and entertainment',
            'bedroom': 'sleeping and rest',
            'bathroom': 'personal hygiene',
            'office': 'work and productivity',
            'dining room': 'eating and dining',
            'garage': 'storage and maintenance',
            'outdoor': 'recreation and gardening'
        }
        
        context['activity'] = activity_map.get(best_scene, 'general activities')
        
        return context
    
    def _infer_scene_context(self, response: str) -> Dict[str, Any]:
        """AI-assisted inference from response content"""
        context = {
            'scene_type': 'unknown',
            'description': '',
            'activity': '',
            'regions': [],
            'relationships': [],
            'context_clues': [],
            'patterns': []
        }
        
        # Look for object mentions to infer scene
        kitchen_indicators = ['stove', 'oven', 'refrigerator', 'microwave', 'dishwasher', 'sink', 'cabinet', 'counter', 'appliance']
        living_indicators = ['sofa', 'couch', 'television', 'tv', 'coffee table', 'lamp', 'cushion']
        office_indicators = ['desk', 'computer', 'monitor', 'chair', 'keyboard', 'mouse', 'printer']
        
        response_lower = response.lower()
        
        if any(word in response_lower for word in kitchen_indicators):
            context['scene_type'] = 'kitchen'
            context['description'] = 'Kitchen space with cooking appliances and food preparation areas.'
            context['activity'] = 'cooking and food preparation'
        elif any(word in response_lower for word in living_indicators):
            context['scene_type'] = 'living room'
            context['description'] = 'Living area with furniture for relaxation and entertainment.'
            context['activity'] = 'relaxation and entertainment'
        elif any(word in response_lower for word in office_indicators):
            context['scene_type'] = 'office'
            context['description'] = 'Office workspace with computer equipment and furniture.'
            context['activity'] = 'work and productivity'
        
        return context
    
    def _analyze_response_content(self, response: str) -> Dict[str, Any]:
        """Content analysis fallback - extract any useful information"""
        context = {
            'scene_type': 'indoor space',  # Safe assumption for most cases
            'description': '',
            'activity': 'various activities',
            'regions': [],
            'relationships': [],
            'context_clues': [],
            'patterns': []
        }
        
        # Use the response itself as description if it's reasonable length
        if len(response.strip()) > 10 and len(response) < 500:
            context['description'] = response.strip()[:200] + ('...' if len(response) > 200 else '')
        else:
            context['description'] = 'Space with various objects and features visible.'
        
        # Try to extract at least one useful insight
        if 'kitchen' in response.lower():
            context['scene_type'] = 'kitchen'
            context['activity'] = 'cooking and food preparation'
        elif 'room' in response.lower():
            context['scene_type'] = 'room'
        
        return context
    
    def _is_valid_context(self, context: Dict[str, Any]) -> bool:
        """Check if context has meaningful information"""
        return (
            context.get('scene_type') not in ['unknown', ''] and
            context.get('description', '').strip() != '' and
            len(context.get('description', '')) > 10
        )
    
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