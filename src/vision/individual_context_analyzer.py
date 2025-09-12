"""
Individual Context Analyzer - Advanced multi-image object analysis

This module implements a superior approach to contextual object analysis by providing
GPT-4 Vision with individual object images alongside scene context in a single call.

Key Innovation:
- Individual object images (up to 6 per batch) with full resolution and detail
- Clean scene context image for spatial relationships  
- Single API call analyzes all objects together (consistency + efficiency)
- Eliminates grid confusion and spatial mapping errors

Performance Benefits:
- Higher accuracy through clear individual object presentation
- Better detail recognition with higher resolution images
- Reduced cognitive load for GPT Vision processing
- Consistent reasoning across all objects in batch
"""

import cv2
import numpy as np
import logging
import base64
import io
import json
import os
import time
import random
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image
from dataclasses import dataclass

import openai
from openai import OpenAI

from ..utils.image_optimizer import image_optimizer
from .object_batcher import ObjectBatcher

logger = logging.getLogger(__name__)


@dataclass
class IndividualConfig:
    """Configuration for individual image analysis"""
    max_objects_per_batch: int = 4      # Reduced from 6 to 4 for better rate limit handling
    object_image_size: int = 512        # Size of individual object images (higher for detail)
    batch_overlap: int = 0              # Number of objects to overlap between batches
    crop_padding_ratio: float = 0.25    # Padding around object in crop
    
    # Rate limiting configuration
    max_retries: int = 5                # Maximum retry attempts for API calls
    base_delay: float = 1.0             # Base delay in seconds between retries
    max_delay: float = 60.0             # Maximum delay between retries
    backoff_factor: float = 2.0         # Exponential backoff multiplier
    inter_batch_delay: float = 10.0     # Increased delay between batches to handle rate limits
    jitter: bool = True                 # Add random jitter to delays


class IndividualContextAnalyzer:
    """
    Advanced individual image contextual analysis system.
    
    Provides GPT-4 Vision with individual object images and scene context
    in a single efficient API call, dramatically improving accuracy by eliminating
    grid-based confusion and spatial mapping errors.
    """
    
    def __init__(self, config: Any, individual_config: Optional[IndividualConfig] = None):
        self.config = config
        self.individual_config = individual_config or IndividualConfig()
        self.object_batcher = ObjectBatcher(config)
        
        # Performance tracking with rate limiting stats
        self.processing_stats = {
            'images_processed': 0,
            'objects_analyzed': 0,
            'api_calls_made': 0,
            'total_processing_time': 0,
            'individual_batches': 0,
            'average_objects_per_call': 0,
            'rate_limit_hits': 0,
            'total_retry_delays': 0.0,
            'successful_retries': 0,
            'failed_after_retries': 0,
        }
        
        logger.info("🎯 IndividualContextAnalyzer initialized - Advanced multi-image system")
    
    def analyze_objects_with_individual_context(
        self,
        image_path: str,
        objects: List[Any],
        scene_context: Dict[str, Any],
        vision_client
    ) -> List[Dict[str, Any]]:
        """
        Analyze all objects using advanced individual image approach
        
        Args:
            image_path: Path to original image
            objects: List of detected objects
            scene_context: Scene analysis results
            vision_client: OpenAI vision client
            
        Returns:
            List of enhanced object analyses with accurate identifications
        """
        start_time = time.time()
        logger.info(f"🎯 Analyzing {len(objects)} objects with individual context approach")
        
        try:
            # Load original image
            original_image = cv2.imread(image_path)
            if original_image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Split objects into batches if needed
            max_per_batch = self.individual_config.max_objects_per_batch
            if len(objects) > max_per_batch:
                logger.info(f"📦 Using MULTI-BATCH processing: {len(objects)} objects in batches of {max_per_batch}")
                return self._analyze_with_multiple_batches(
                    original_image, image_path, objects, scene_context, vision_client
                )
            else:
                logger.info(f"✅ Using SINGLE-BATCH processing: {len(objects)} objects")
                return self._analyze_with_single_batch(
                    original_image, image_path, objects, scene_context, vision_client, 1
                )
                
        except Exception as e:
            logger.error(f"Individual image analysis failed: {e}")
            return self._create_fallback_results(objects)
        finally:
            processing_time = time.time() - start_time
            self._update_stats(len(objects), processing_time)
            
            # Print rate limiting summary if we had any issues
            if self.processing_stats['rate_limit_hits'] > 0:
                self.print_rate_limit_summary()
    
    def _analyze_with_single_batch(
        self,
        original_image: np.ndarray,
        image_path: str,
        objects: List[Any],
        scene_context: Dict[str, Any],
        vision_client,
        start_index: int = 1
    ) -> List[Dict[str, Any]]:
        """Analyze all objects in a single batch using individual images"""
        
        # Step 1: Create clean scene image (no annotations)
        clean_scene = original_image.copy()
        
        # Step 2: Extract individual object crops
        individual_objects = self._extract_individual_objects(original_image, objects)
        
        # Step 3: Run multi-image analysis
        analysis_results = self._run_individual_context_analysis(
            clean_scene, individual_objects, objects, scene_context, vision_client, start_index
        )
        
        # Step 4: Process results into enhanced format  
        enhanced_results = []
        for i, obj in enumerate(objects):
            # Use global index for both result tracking and analysis lookup
            original_index = getattr(obj, 'original_yoloe_index', start_index + i)
            
            # NEW: Use global object ID for analysis lookup (matches what GPT returns)
            analysis_key = f"object_{original_index}"
            object_analysis = analysis_results.get(analysis_key, {})
            
            logger.info(f"✅ Object {original_index} -> {object_analysis.get('identification', 'NO ANALYSIS FOUND')}")
            
            # Log if analysis is missing for debugging
            if not object_analysis:
                logger.warning(f"🔍 No analysis found for object_{original_index}")
            
            enhanced_result = self._create_enhanced_result(obj, object_analysis, original_index)
            enhanced_result['original_yoloe_index'] = original_index
            enhanced_results.append(enhanced_result)
        
        self.processing_stats['api_calls_made'] += 1
        self.processing_stats['individual_batches'] += 1
        
        logger.info(f"✅ Individual analysis completed: {len(enhanced_results)} objects in single call")
        return enhanced_results
    
    def _analyze_with_multiple_batches(
        self,
        original_image: np.ndarray,
        image_path: str,
        objects: List[Any],
        scene_context: Dict[str, Any],
        vision_client
    ) -> List[Dict[str, Any]]:
        """Split objects into multiple batches for large scenes"""
        
        max_per_batch = self.individual_config.max_objects_per_batch
        object_batches = [objects[i:i + max_per_batch] for i in range(0, len(objects), max_per_batch)]
        
        logger.info(f"📦 Large scene - splitting {len(objects)} objects into {len(object_batches)} batches (batch_size={max_per_batch})")
        logger.info(f"📦 Batch sizes: {[len(batch) for batch in object_batches]}")
        
        all_results = []
        global_object_index = 1  # Start at 1 for consistency with codebase
        
        for batch_idx, batch_objects in enumerate(object_batches):
            batch_end_index = global_object_index + len(batch_objects) - 1
            logger.info(f"📦 Processing batch {batch_idx + 1}/{len(object_batches)}: Objects {global_object_index}-{batch_end_index}")
            
            # Add inter-batch delay to prevent rate limiting (except for first batch)
            if batch_idx > 0:
                delay = self.individual_config.inter_batch_delay
                if self.individual_config.jitter:
                    # Add small jitter to inter-batch delays
                    jitter = random.uniform(-0.5, 0.5)
                    delay += jitter
                delay = max(delay, 0.5)  # Minimum 500ms
                logger.info(f"Waiting {delay:.1f}s between batches to prevent rate limiting")
                time.sleep(delay)
            
            batch_results = self._analyze_with_single_batch(
                original_image, image_path, batch_objects, scene_context, vision_client, global_object_index
            )
            
            # Fix object IDs to maintain global sequential indexing across batches (1-based)
            for result in batch_results:
                result['object_id'] = global_object_index
                result['contextual_analysis']['object_id'] = global_object_index
                global_object_index += 1
            
            all_results.extend(batch_results)
        
        return all_results
    
    def _extract_individual_objects(self, image: np.ndarray, objects: List[Any]) -> List[np.ndarray]:
        """Extract individual object crops with padding"""
        
        individual_crops = []
        
        for obj in objects:
            crop = self._extract_object_crop(image, obj)
            individual_crops.append(crop)
        
        # Use object batcher to process individual images
        processed_images = self.object_batcher.create_individual_object_images(individual_crops)
        
        logger.info(f"Extracted {len(processed_images)} individual object images")
        return processed_images
    
    def _extract_object_crop(self, image: np.ndarray, obj: Any) -> np.ndarray:
        """Extract object crop with padding"""
        
        h, w = image.shape[:2]
        bbox = getattr(obj, 'bbox', [0, 0, 100, 100])
        x1, y1, x2, y2 = [int(c) for c in bbox]
        
        # Add padding
        padding_ratio = self.individual_config.crop_padding_ratio
        obj_width = max(1, x2 - x1)
        obj_height = max(1, y2 - y1)
        
        padding_x = int(obj_width * padding_ratio)
        padding_y = int(obj_height * padding_ratio)
        
        # Calculate crop bounds
        crop_x1 = max(0, x1 - padding_x)
        crop_y1 = max(0, y1 - padding_y)
        crop_x2 = min(w, x2 + padding_x)
        crop_y2 = min(h, y2 + padding_y)
        
        return image[crop_y1:crop_y2, crop_x1:crop_x2]
    
    def _run_individual_context_analysis(
        self,
        scene_image: np.ndarray,
        individual_objects: List[np.ndarray],
        objects: List[Any],
        scene_context: Dict[str, Any],
        vision_client,
        start_index: int = 1
    ) -> Dict[str, Any]:
        """Run individual context analysis with scene + individual object images"""
        
        try:
            # Convert scene image to base64
            scene_b64 = self._image_to_base64(scene_image)
            if not scene_b64:
                raise ValueError("Failed to encode scene image")
            
            # Convert individual object images to base64
            object_b64_list = []
            for obj_img in individual_objects:
                obj_b64 = self._image_to_base64(obj_img)
                if obj_b64:
                    object_b64_list.append(obj_b64)
            
            if not object_b64_list:
                raise ValueError("Failed to encode object images")
            
            # Build comprehensive prompt with start index for proper object ID mapping
            prompt = self._build_individual_context_prompt(len(object_b64_list), scene_context, start_index)
            
            # Make API call with multiple images
            response = self._call_vision_api_multi_image(
                vision_client, prompt, scene_b64, object_b64_list
            )
            
            # Parse response
            analysis_results = self._parse_individual_analysis_response(response, len(object_b64_list), start_index)
            
            logger.info(f"✅ Individual context analysis completed for {len(object_b64_list)} objects")
            return analysis_results
            
        except Exception as e:
            logger.error(f"Individual context analysis failed: {e}")
            return {}
    
    def _build_individual_context_prompt(self, num_objects: int, scene_context: Dict[str, Any], start_index: int = 1) -> str:
        """Build comprehensive prompt for individual context analysis with explicit object-to-image mapping"""
        
        scene_type = scene_context.get('scene_type', 'unknown')
        scene_desc = scene_context.get('description', '')
        num_images = num_objects + 1  # objects + 1 scene context
        
        # Build explicit object-to-image mapping
        image_mapping = "IMAGE 1: Scene context showing complete scene\n"
        for i in range(num_objects):
            global_object_id = start_index + i
            image_mapping += f"IMAGE {i + 2}: Object {global_object_id} (cropped from the scene above)\n"
        
        # Build response format with global object IDs
        response_format = ""
        for i in range(num_objects):
            global_object_id = start_index + i
            response_format += f"Object {global_object_id}: [accurate identification]\n"
        
        prompt = f"""You are analyzing {num_objects} objects using INDIVIDUAL IMAGE ANALYSIS for maximum accuracy.

SCENE CONTEXT:
- Scene Type: {scene_type}
- Description: {scene_desc}
- Activity: {scene_context.get('activity', 'unknown')}

EXPLICIT IMAGE-TO-OBJECT MAPPING:
{image_mapping.strip()}

ANALYSIS APPROACH:
For each individual object image (Images 2-{num_images}):
1. Use SCENE IMAGE (Image 1) to understand the overall context and environment
2. Examine INDIVIDUAL OBJECT IMAGE for detailed characteristics, materials, and features
3. Combine scene context with object details for accurate identification
4. CRITICAL: Respond using the EXACT object ID shown in the image mapping above

RESPONSE FORMAT:
Provide exactly this format using the correct object IDs:

{response_format.strip()}

IDENTIFICATION GUIDELINES:
- Be specific (e.g., "kitchen sink" not "object")  
- Use scene context to inform identification (environment provides important clues)
- Focus on object details visible in individual images
- Consider functional relationships and typical use patterns
- If genuinely uncertain, say "unknown" rather than guess
- CRITICAL: Use the exact Object IDs specified above (Object {start_index} through Object {start_index + num_objects - 1})

CRITICAL REQUIREMENTS:
- Each object gets dedicated attention with its individual high-resolution image
- Use the EXACT object IDs from the image mapping - no generic Object 1, 2, 3, 4
- Direct object-to-identification correlation using specified IDs
- Use both scene context AND individual object details for best accuracy
- Respond with exactly {num_objects} object identifications using correct IDs

Focus on accuracy through detailed individual examination combined with scene context."""
        
        return prompt
    
    def _call_vision_api_multi_image(
        self, 
        vision_client, 
        prompt: str, 
        scene_b64: str, 
        object_b64_list: List[str]
    ) -> str:
        """Call Vision API with scene + multiple individual object images with exponential backoff"""
        
        for attempt in range(self.individual_config.max_retries + 1):
            try:
                # Build message content with scene + individual objects
                message_content = [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{scene_b64}"}
                    }
                ]
                
                # Add individual object images
                for i, obj_b64 in enumerate(object_b64_list):
                    message_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{obj_b64}"}
                    })
                
                # INTERCEPT: Save actual GPT inputs for debugging (only on first attempt)
                if attempt == 0:
                    self._save_gpt_inputs_individual(prompt, scene_b64, object_b64_list)
                
                # Call Vision API with retry configuration
                response = vision_client.with_options(
                    max_retries=1  # OpenAI client internal retries (reduced for custom handling)
                ).chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {
                            "role": "user",
                            "content": message_content
                        }
                    ],
                    max_tokens=2000,
                    timeout=30
                )
                
                return response.choices[0].message.content
                
            except openai.RateLimitError as e:
                self.processing_stats['rate_limit_hits'] += 1
                
                if attempt == self.individual_config.max_retries:
                    logger.error(f"🚨 CRITICAL: Rate limit exceeded after {self.individual_config.max_retries} retries: {e}")
                    logger.error(f"🚨 This will cause objects to show as generic 'object' labels instead of GPT descriptions")
                    self.processing_stats['failed_after_retries'] += 1
                    return ""
                
                # Calculate exponential backoff delay
                delay = self._calculate_backoff_delay(attempt)
                self.processing_stats['total_retry_delays'] += delay
                logger.warning(f"Rate limited (429), retrying in {delay:.1f}s (attempt {attempt + 1}/{self.individual_config.max_retries + 1})")
                time.sleep(delay)
                
                if attempt == self.individual_config.max_retries - 1:
                    self.processing_stats['successful_retries'] += 1
                
            except (openai.APIConnectionError, openai.APITimeoutError) as e:
                if attempt == self.individual_config.max_retries:
                    logger.error(f"🚨 CRITICAL: API connection/timeout error after {self.individual_config.max_retries} retries: {e}")
                    logger.error(f"🚨 This will cause objects to show as generic 'object' labels instead of GPT descriptions")
                    return ""
                
                delay = self._calculate_backoff_delay(attempt, base_multiplier=0.5)  # Shorter delays for connection issues
                logger.warning(f"API connection issue, retrying in {delay:.1f}s: {e}")
                time.sleep(delay)
                
            except openai.APIStatusError as e:
                # Don't retry on 4xx client errors (except 429 handled above)
                if 400 <= e.status_code < 500 and e.status_code != 429:
                    logger.error(f"Client error {e.status_code}, not retrying: {e}")
                    return ""
                
                if attempt == self.individual_config.max_retries:
                    logger.error(f"🚨 CRITICAL: API status error after {self.individual_config.max_retries} retries: {e}")
                    logger.error(f"🚨 This will cause objects to show as generic 'object' labels instead of GPT descriptions")
                    return ""
                
                delay = self._calculate_backoff_delay(attempt)
                logger.warning(f"API error {e.status_code}, retrying in {delay:.1f}s")
                time.sleep(delay)
                
            except Exception as e:
                logger.error(f"🚨 CRITICAL: Unexpected error during Vision API call: {e}")
                logger.error(f"🚨 This will cause objects to show as generic 'object' labels instead of GPT descriptions")
                return ""
        
        return ""
    
    def _calculate_backoff_delay(self, attempt: int, base_multiplier: float = 1.0) -> float:
        """Calculate exponential backoff delay with optional jitter"""
        delay = min(
            self.individual_config.base_delay * base_multiplier * (self.individual_config.backoff_factor ** attempt),
            self.individual_config.max_delay
        )
        
        if self.individual_config.jitter:
            # Add ±25% jitter to prevent thundering herd
            jitter_range = delay * 0.25
            delay += random.uniform(-jitter_range, jitter_range)
        
        return max(delay, 0.1)  # Minimum 100ms delay
    
    def _save_gpt_inputs_individual(self, prompt: str, scene_b64: str, object_b64_list: List[str]):
        """Save the actual GPT inputs for debugging/inspection"""
        
        try:
            # Create debug directory if it doesn't exist
            debug_dir = "/Users/treytrusko/Playing/SegmentationPH"
            os.makedirs(debug_dir, exist_ok=True)
            
            # Save the prompt
            prompt_file = os.path.join(debug_dir, "gpt_individual_prompt.txt")
            with open(prompt_file, 'w') as f:
                f.write(prompt)
            
            # Save scene image
            scene_image_data = base64.b64decode(scene_b64)
            scene_file = os.path.join(debug_dir, "gpt_individual_scene.jpg")
            with open(scene_file, 'wb') as f:
                f.write(scene_image_data)
            
            # Save individual object images
            for i, obj_b64 in enumerate(object_b64_list):
                obj_image_data = base64.b64decode(obj_b64)
                obj_file = os.path.join(debug_dir, f"gpt_individual_object_{i+1}.jpg")
                with open(obj_file, 'wb') as f:
                    f.write(obj_image_data)
            
            # Save the complete API call structure as JSON for reference
            api_call = {
                "model": "gpt-4o-mini",
                "approach": "individual_image_analysis",
                "total_images": len(object_b64_list) + 1,
                "scene_image": "gpt_individual_scene.jpg",
                "object_images": [f"gpt_individual_object_{i+1}.jpg" for i in range(len(object_b64_list))],
                "max_tokens": 2000,
                "timeout": 30
            }
            
            api_file = os.path.join(debug_dir, "gpt_individual_api_call.json")
            with open(api_file, 'w') as f:
                json.dump(api_call, f, indent=2)
            
            logger.info(f"✅ GPT individual analysis inputs saved to: {debug_dir}/gpt_individual_*")
            print(f"\n🎯 INDIVIDUAL IMAGE ANALYSIS - GPT INPUTS SAVED:")
            print(f"   📝 Prompt: {prompt_file}")
            print(f"   🖼️  Scene: {scene_file}")
            print(f"   🎯 Objects: {len(object_b64_list)} individual images")
            print(f"   📋 API Call: {api_file}")
            
        except Exception as e:
            logger.error(f"Failed to save GPT individual inputs: {e}")
    
    def _parse_individual_analysis_response(self, response: str, num_objects: int, start_index: int = 1) -> Dict[str, Any]:
        """Parse individual analysis response into structured format"""
        
        results = {}
        
        if not response:
            logger.warning(f"🚨 Empty response received for batch parsing!")
            return results
        
        logger.info(f"🔍 DEBUG: Parsing GPT response for {num_objects} objects: {response[:200]}...")
        
        lines = response.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for "Object X:" pattern
            line_lower = line.lower()
            if 'object' in line_lower and ':' in line:
                try:
                    # Extract object number and identification
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        obj_part = parts[0].strip().lower()
                        identification = parts[1].strip()
                        
                        # Extract number
                        import re
                        number_match = re.search(r'object\s*(\d+)', obj_part)
                        if number_match:
                            obj_num = int(number_match.group(1))
                            
                            # Check if this is a valid global object ID for this batch
                            expected_range_start = start_index
                            expected_range_end = start_index + num_objects - 1
                            
                            if expected_range_start <= obj_num <= expected_range_end and identification:
                                # Store using global object ID as key
                                results[f"object_{obj_num}"] = {
                                    'identification': identification,
                                    'refined_label': identification.split('.')[0].strip(),
                                    'confidence': 90,  # High confidence for individual analysis
                                    'analysis_method': 'individual_image_context'
                                }
                                logger.info(f"🔍 DEBUG: Stored object_{obj_num} -> {identification}")
                            else:
                                logger.warning(f"🔍 GPT returned object_{obj_num} but expected range {expected_range_start}-{expected_range_end} - ignoring")
                                
                except (ValueError, IndexError):
                    continue
        
        logger.info(f"✅ Parsed {len(results)} object identifications from individual analysis (expected {num_objects})")
        if len(results) != num_objects:
            logger.warning(f"⚠️  PARSING MISMATCH: Expected {num_objects} objects but parsed {len(results)} - this may cause missing labels!")
        return results
    
    def _create_enhanced_result(self, obj: Any, analysis: Dict[str, Any], obj_id: int) -> Dict[str, Any]:
        """Create enhanced result format compatible with enhanced pipeline"""
        
        identification = analysis.get('identification', 'unknown')
        refined_label = analysis.get('refined_label', getattr(obj, 'yoloe_class', 'unknown'))
        
        return {
            'object_id': obj_id,
            'original_object': obj,
            'contextual_analysis': {
                'object_id': obj_id,
                'refined_label': refined_label,
                'confidence': analysis.get('confidence', 80),
                'contextual_clues': ['Individual image analysis with scene context'],
                'spatial_analysis': identification,
                'reasoning': f'Identified using individual image analysis: {identification}',
                'functional_relationships': []
            },
            'spatial_info': {'method': 'individual_image'},
            'confidence_scores': {
                'yoloe_confidence': getattr(obj, 'yoloe_confidence', 0),
                'vision_confidence': analysis.get('confidence', 80) / 100.0,
                'combined_confidence': max(
                    getattr(obj, 'yoloe_confidence', 0),
                    analysis.get('confidence', 80) / 100.0
                ),
                'confidence_delta': analysis.get('confidence', 80) / 100.0 - getattr(obj, 'yoloe_confidence', 0)
            }
        }
    
    def _create_fallback_results(self, objects: List[Any]) -> List[Dict[str, Any]]:
        """Create fallback results when individual analysis fails"""
        
        fallback_results = []
        
        for i, obj in enumerate(objects):
            fallback_result = {
                'object_id': i + 1,
                'original_object': obj,
                'contextual_analysis': {
                    'object_id': i + 1,
                    'refined_label': getattr(obj, 'yoloe_class', 'unknown'),
                    'confidence': int(getattr(obj, 'yoloe_confidence', 0) * 100),
                    'contextual_clues': ['Individual analysis failed - using YOLOE only'],
                    'spatial_analysis': 'Individual analysis not available',
                    'reasoning': 'Fallback to YOLOE detection due to individual analysis failure',
                    'functional_relationships': []
                },
                'spatial_info': {'method': 'fallback'},
                'confidence_scores': {
                    'yoloe_confidence': getattr(obj, 'yoloe_confidence', 0),
                    'vision_confidence': 0.0,
                    'combined_confidence': getattr(obj, 'yoloe_confidence', 0),
                    'confidence_delta': 0.0
                }
            }
            fallback_results.append(fallback_result)
        
        return fallback_results
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert image to base64 string"""
        
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(image_rgb)
            
            # Convert PIL image to bytes
            img_buffer = io.BytesIO()
            pil_image.save(img_buffer, format='JPEG', quality=85)
            img_bytes = img_buffer.getvalue()
            
            # Convert to base64
            img_b64 = base64.b64encode(img_bytes).decode('utf-8')
            
            return img_b64
            
        except Exception as e:
            logger.error(f"Image to base64 conversion failed: {e}")
            return ""
    
    def _update_stats(self, num_objects: int, processing_time: float):
        """Update processing statistics"""
        
        self.processing_stats['images_processed'] += 1
        self.processing_stats['objects_analyzed'] += num_objects
        self.processing_stats['total_processing_time'] += processing_time
        
        # Calculate average objects per call
        if self.processing_stats['api_calls_made'] > 0:
            self.processing_stats['average_objects_per_call'] = (
                self.processing_stats['objects_analyzed'] / 
                self.processing_stats['api_calls_made']
            )
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get comprehensive processing statistics including rate limiting metrics"""
        
        stats = self.processing_stats.copy()
        
        if stats['images_processed'] > 0:
            stats['average_processing_time'] = (
                stats['total_processing_time'] / stats['images_processed']
            )
        
        if stats['api_calls_made'] > 0:
            stats['rate_limit_percentage'] = (
                stats['rate_limit_hits'] / stats['api_calls_made'] * 100
            )
        
        if stats['rate_limit_hits'] > 0:
            stats['average_retry_delay'] = (
                stats['total_retry_delays'] / stats['rate_limit_hits']
            )
        
        return stats
    
    def print_rate_limit_summary(self):
        """Print a summary of rate limiting performance"""
        stats = self.get_processing_stats()
        
        logger.info("\n📊 Rate Limiting Performance Summary:")
        logger.info(f"   API Calls Made: {stats['api_calls_made']}")
        logger.info(f"   Rate Limit Hits: {stats['rate_limit_hits']} ({stats.get('rate_limit_percentage', 0):.1f}%)")
        logger.info(f"   Successful Retries: {stats['successful_retries']}")
        logger.info(f"   Failed After Retries: {stats['failed_after_retries']}")
        
        if stats['total_retry_delays'] > 0:
            logger.info(f"   Total Retry Delays: {stats['total_retry_delays']:.1f}s")
            logger.info(f"   Average Retry Delay: {stats.get('average_retry_delay', 0):.1f}s")
        
        # Rate limiting recommendations
        rate_limit_pct = stats.get('rate_limit_percentage', 0)
        if rate_limit_pct > 30:
            logger.warning(f"   ⚠️  High rate limiting ({rate_limit_pct:.1f}%) - consider increasing inter_batch_delay")
        elif rate_limit_pct > 10:
            logger.info(f"   ℹ️  Moderate rate limiting ({rate_limit_pct:.1f}%) - current settings are working")
        else:
            logger.info(f"   ✅ Low rate limiting ({rate_limit_pct:.1f}%) - excellent performance")
    
    def reset_statistics(self):
        """Reset all processing statistics"""
        
        self.processing_stats = {key: 0 for key in self.processing_stats}
        logger.info("📊 Individual analyzer statistics reset")