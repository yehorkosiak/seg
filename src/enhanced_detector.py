"""
Enhanced YOLOE Detector with Category Classification

This module provides an enhanced version of YOLOEDetector that automatically
adds category and classification metadata to detection results.
"""

import logging
from typing import Dict, List, Optional, Union
from pathlib import Path

from .yoloe_detector import YOLOEDetector
from .classification import CategoryClassifier

logger = logging.getLogger(__name__)


class EnhancedYOLOEDetector:
    """
    Enhanced YOLOE detector with automatic category classification.
    
    This class wraps the standard YOLOEDetector and automatically enhances
    detection results with category and classification information using
    a hybrid pattern matching + LLM approach.
    
    Features:
    - All standard YOLOEDetector functionality
    - Automatic category classification (Electronics, Furniture, etc.)
    - Personal vs Structural classification
    - Cost-optimized LLM usage with intelligent caching
    - Comprehensive performance monitoring
    """
    
    def __init__(
        self,
        model_size: str = 's',
        model_version: str = 'v8',
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.5,
        device: Optional[str] = None,
        # Classification parameters
        enable_classification: bool = True,
        classification_config_path: Optional[str] = None,
        enable_llm_fallback: bool = True,
        openai_api_key: Optional[str] = None,
        cache_classifications: bool = True
    ):
        """
        Initialize enhanced YOLOE detector.
        
        Args:
            model_size: YOLOE model size ('s', 'm', 'l')
            model_version: Model version ('v8', '11')
            confidence_threshold: Minimum confidence for detections
            iou_threshold: IoU threshold for NMS
            device: Device to use ('cuda', 'cpu', or None for auto)
            enable_classification: Enable category classification
            classification_config_path: Path to classification config
            enable_llm_fallback: Enable LLM for ambiguous cases
            openai_api_key: OpenAI API key (uses env var if not provided)
            cache_classifications: Enable result caching
        """
        # Initialize base detector
        self.detector = YOLOEDetector(
            model_size=model_size,
            model_version=model_version,
            confidence_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            device=device
        )
        
        # Initialize classification system if enabled
        self.classifier = None
        self.enable_classification = enable_classification
        
        if enable_classification:
            try:
                self.classifier = CategoryClassifier(
                    config_path=classification_config_path,
                    enable_llm=enable_llm_fallback,
                    enable_cache=cache_classifications,
                    openai_api_key=openai_api_key
                )
                logger.info("Category classification enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize classification: {e}")
                self.enable_classification = False
    
    def detect_image(
        self,
        image: Union[str, Path],
        prompt: Optional[str] = None,
        prompt_type: str = 'text',
        return_masks: bool = True,
        image_context: Optional[Dict] = None
    ) -> Dict:
        """
        Detect objects in an image with automatic classification.
        
        Args:
            image: Input image (path, PIL Image, or numpy array)
            prompt: Text prompt for detection (e.g., "person, car, dog")
            prompt_type: Type of prompt ('text', 'visual', 'free')
            return_masks: Whether to return segmentation masks
            image_context: Optional context about the image (room type, etc.)
            
        Returns:
            Enhanced detection results with category classification
        """
        # Get base detection results
        results = self.detector.detect_image(
            image=image,
            prompt=prompt,
            prompt_type=prompt_type,
            return_masks=return_masks
        )
        
        # Enhance with classification if enabled
        if self.enable_classification and self.classifier:
            try:
                enhanced_results = self.classifier.enhance_detections(results, image_context)
                return enhanced_results
            except Exception as e:
                logger.warning(f"Classification enhancement failed: {e}")
                return results
        
        return results
    
    def detect_batch(
        self,
        image_paths: List[Union[str, Path]],
        prompt: Optional[str] = None,
        prompt_type: str = 'free',
        batch_size: int = 1,
        image_contexts: Optional[List[Optional[Dict]]] = None
    ) -> List[Dict]:
        """
        Detect objects in multiple images with classification.
        
        Args:
            image_paths: List of image paths
            prompt: Text prompt for detection
            prompt_type: Type of prompt ('text', 'visual', 'free')
            batch_size: Batch size for processing
            image_contexts: Optional contexts for each image
            
        Returns:
            List of enhanced detection results
        """
        # Get base detection results
        results = self.detector.detect_batch(
            image_paths=image_paths,
            prompt=prompt,
            prompt_type=prompt_type,
            batch_size=batch_size
        )
        
        # Enhance with classification if enabled
        if self.enable_classification and self.classifier:
            try:
                if image_contexts is None:
                    image_contexts = [None] * len(results)
                
                enhanced_results = []
                for i, result in enumerate(results):
                    context = image_contexts[i] if i < len(image_contexts) else None
                    enhanced_result = self.classifier.enhance_detections(result, context)
                    enhanced_results.append(enhanced_result)
                
                return enhanced_results
                
            except Exception as e:
                logger.warning(f"Batch classification enhancement failed: {e}")
                return results
        
        return results
    
    def classify_objects(
        self, 
        object_names: List[str],
        contexts: Optional[List[Optional[Dict]]] = None
    ) -> List[Dict]:
        """
        Classify objects without detection (standalone classification).
        
        Args:
            object_names: List of object names to classify
            contexts: Optional context for each object
            
        Returns:
            List of classification results
        """
        if not self.enable_classification or not self.classifier:
            raise RuntimeError("Classification is not enabled or available")
        
        results = self.classifier.classify_batch(object_names, contexts)
        
        # Convert to simple dict format
        return [
            {
                'object_name': result.object_name,
                'category': result.category,
                'classification': result.classification,
                'confidence': result.confidence,
                'method': result.method,
                'reasoning': result.reasoning
            }
            for result in results
        ]
    
    def get_classification_statistics(self) -> Dict:
        """Get comprehensive classification performance statistics."""
        if not self.enable_classification or not self.classifier:
            return {'error': 'Classification not enabled'}
        
        return self.classifier.get_statistics()
    
    def get_detector_info(self) -> Dict:
        """Get information about the underlying detector."""
        return self.detector.get_model_info()
    
    def set_classification_enabled(self, enabled: bool):
        """Enable or disable classification processing."""
        self.enable_classification = enabled and self.classifier is not None
        logger.info(f"Classification {'enabled' if self.enable_classification else 'disabled'}")
    
    def reload_classification_config(self):
        """Reload classification configuration from file."""
        if self.classifier:
            self.classifier.config_manager.reload_config()
            logger.info("Classification configuration reloaded")
    
    def optimize_classification_performance(self):
        """Run classification performance optimization."""
        if self.classifier:
            self.classifier.optimize_performance()
    
    def reset_classification_statistics(self):
        """Reset all classification statistics."""
        if self.classifier:
            self.classifier.reset_statistics()
    
    def estimate_classification_cost(
        self, 
        num_objects: int,
        pattern_match_rate: float = 0.8
    ) -> Dict:
        """
        Estimate cost for classifying a number of objects.
        
        Args:
            num_objects: Number of objects to classify
            pattern_match_rate: Expected rate of pattern matches (0.0-1.0)
            
        Returns:
            Cost estimation details
        """
        if not self.enable_classification or not self.classifier or not self.classifier.llm_client:
            return {'error': 'LLM classification not available'}
        
        # Estimate objects that will need LLM
        llm_objects = int(num_objects * (1 - pattern_match_rate))
        
        if llm_objects == 0:
            return {
                'total_objects': num_objects,
                'pattern_matches': num_objects,
                'llm_classifications': 0,
                'estimated_cost_usd': 0.0
            }
        
        # Estimate cost using LLM client
        cost = self.classifier.llm_client.estimate_batch_cost(llm_objects)
        
        return {
            'total_objects': num_objects,
            'pattern_matches': num_objects - llm_objects,
            'llm_classifications': llm_objects,
            'estimated_cost_usd': cost
        }
    
    # Delegate other methods to base detector
    def __getattr__(self, name):
        """Delegate unknown attributes to the base detector."""
        return getattr(self.detector, name)


def create_enhanced_detector(
    config_path: Optional[str] = None,
    **kwargs
) -> EnhancedYOLOEDetector:
    """
    Factory function to create an enhanced detector with sensible defaults.
    
    Args:
        config_path: Path to classification configuration
        **kwargs: Additional arguments for EnhancedYOLOEDetector
        
    Returns:
        Configured EnhancedYOLOEDetector instance
    """
    # Set sensible defaults
    defaults = {
        'model_size': 's',  # Fast model for real-time use
        'enable_classification': True,
        'enable_llm_fallback': True,
        'cache_classifications': True
    }
    
    # Override defaults with provided kwargs
    defaults.update(kwargs)
    
    return EnhancedYOLOEDetector(
        classification_config_path=config_path,
        **defaults
    )