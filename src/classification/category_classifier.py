"""
Category Classifier - Main Orchestrator

This module provides the main CategoryClassifier class that orchestrates 
pattern matching, LLM fallback, and caching for object classification.
"""

import logging
import time
from typing import Dict, List, Optional, Any, Tuple, Union
from dataclasses import dataclass
from pathlib import Path

from .config_manager import ConfigManager
from .pattern_matcher import PatternMatcher, CategoryMatch
from .cache import ClassificationCache
from .llm_client import LLMClient, ClassificationRequest, ClassificationResult, BatchOptimizer

logger = logging.getLogger(__name__)


@dataclass
class EnhancedClassificationResult:
    """Enhanced classification result with detailed metadata."""
    object_name: str
    category: str
    classification: str  # Personal or Structural
    confidence: float
    method: str  # pattern_match, llm_fallback, cached
    processing_time_ms: float
    matched_pattern: Optional[str] = None
    reasoning: Optional[str] = None
    ambiguity_score: Optional[float] = None
    fallback_reason: Optional[str] = None


class CategoryClassifier:
    """
    Main orchestrator for category classification system.
    
    Features:
    - Hybrid classification: Pattern matching + LLM fallback
    - Intelligent caching for cost optimization
    - Batch processing for multiple objects
    - Comprehensive performance monitoring
    - Configurable confidence thresholds
    """
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        enable_llm: bool = True,
        enable_cache: bool = True,
        llm_confidence_threshold: float = 0.8,
        pattern_confidence_threshold: float = 0.7,
        max_batch_size: int = 10,
        openai_api_key: Optional[str] = None
    ):
        """
        Initialize category classifier.
        
        Args:
            config_path: Path to configuration file
            enable_llm: Enable LLM fallback for ambiguous cases
            enable_cache: Enable result caching
            llm_confidence_threshold: Minimum confidence to use LLM
            pattern_confidence_threshold: Minimum confidence to accept pattern match
            max_batch_size: Maximum objects per LLM batch
            openai_api_key: OpenAI API key for LLM client
        """
        self.enable_llm = enable_llm
        self.enable_cache = enable_cache
        self.llm_confidence_threshold = llm_confidence_threshold
        self.pattern_confidence_threshold = pattern_confidence_threshold
        
        # Load configuration
        self.config_manager = ConfigManager(config_path)
        config = self.config_manager.get_config()
        
        # Initialize pattern matcher
        category_patterns = self.config_manager.get_category_patterns()
        self.pattern_matcher = PatternMatcher(category_patterns)
        
        # Initialize cache if enabled
        self.cache = None
        if enable_cache:
            cache_config = config.cache_config or {}
            self.cache = ClassificationCache(
                max_size=cache_config.get('max_size', 1000),
                ttl_seconds=cache_config.get('ttl_hours', 24) * 3600 if cache_config.get('ttl_hours') else None
            )
        
        # Initialize LLM client if enabled
        self.llm_client = None
        self.batch_optimizer = None
        if enable_llm:
            llm_config = config.llm_config
            try:
                self.llm_client = LLMClient(
                    api_key=openai_api_key,
                    model=llm_config.model,
                    max_tokens=llm_config.max_tokens,
                    temperature=llm_config.temperature,
                    timeout_seconds=llm_config.timeout_seconds,
                    max_retries=llm_config.max_retries,
                    batch_size=max_batch_size
                )
                self.batch_optimizer = BatchOptimizer(max_batch_size)
                logger.info("LLM client initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM client: {e}")
                self.enable_llm = False
        
        # Performance tracking
        self.stats = {
            'total_classifications': 0,
            'pattern_matches': 0,
            'llm_fallbacks': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'total_processing_time_ms': 0.0,
            'successful_classifications': 0,
            'failed_classifications': 0
        }
        
        logger.info(f"CategoryClassifier initialized with {len(category_patterns)} categories")
        logger.info(f"Features: LLM={enable_llm}, Cache={enable_cache}")
    
    def classify_single_object(
        self, 
        object_name: str, 
        context: Optional[Dict] = None
    ) -> EnhancedClassificationResult:
        """
        Classify a single object using the hybrid approach.
        
        Args:
            object_name: Name of the object to classify
            context: Optional context information (room, location, etc.)
            
        Returns:
            Enhanced classification result with metadata
        """
        start_time = time.time()
        self.stats['total_classifications'] += 1
        
        try:
            # Step 1: Check cache
            if self.cache:
                cached_result = self.cache.get(object_name, context)
                if cached_result:
                    self.stats['cache_hits'] += 1
                    processing_time = (time.time() - start_time) * 1000
                    self.stats['total_processing_time_ms'] += processing_time
                    
                    return EnhancedClassificationResult(
                        object_name=object_name,
                        category=cached_result['category'],
                        classification=cached_result['classification'],
                        confidence=cached_result['confidence'],
                        method='cached',
                        processing_time_ms=processing_time,
                        matched_pattern=cached_result.get('matched_pattern'),
                        reasoning=cached_result.get('reasoning')
                    )
                else:
                    self.stats['cache_misses'] += 1
            
            # Step 2: Pattern matching
            pattern_matches = self.pattern_matcher.find_category_matches(object_name)
            
            if pattern_matches:
                best_match = pattern_matches[0]
                
                # Check if pattern match is confident enough
                if best_match.confidence >= self.pattern_confidence_threshold:
                    result = self._create_result_from_pattern(object_name, best_match, start_time)
                    self._cache_result(object_name, result, context)
                    self.stats['pattern_matches'] += 1
                    self.stats['successful_classifications'] += 1
                    return result
                
                # Pattern match exists but low confidence - check for ambiguity
                ambiguity_score = self._calculate_ambiguity(pattern_matches)
                
                if ambiguity_score < 0.3 and self.enable_llm:  # Low ambiguity, try LLM
                    result = self._classify_with_llm(object_name, context, start_time, 
                                                   fallback_reason="Low pattern confidence")
                    if result.confidence >= self.llm_confidence_threshold:
                        self._cache_result(object_name, result, context)
                        self.stats['llm_fallbacks'] += 1
                        self.stats['successful_classifications'] += 1
                        return result
                
                # Fall back to best pattern match
                result = self._create_result_from_pattern(object_name, best_match, start_time)
                result.ambiguity_score = ambiguity_score
                result.fallback_reason = "LLM unavailable or low confidence"
                self._cache_result(object_name, result, context)
                self.stats['pattern_matches'] += 1
                self.stats['successful_classifications'] += 1
                return result
            
            # Step 3: No pattern matches - use LLM if available
            if self.enable_llm:
                result = self._classify_with_llm(object_name, context, start_time,
                                               fallback_reason="No pattern matches")
                self._cache_result(object_name, result, context)
                self.stats['llm_fallbacks'] += 1
                if result.confidence > 0:
                    self.stats['successful_classifications'] += 1
                else:
                    self.stats['failed_classifications'] += 1
                return result
            
            # Step 4: Complete fallback
            processing_time = (time.time() - start_time) * 1000
            self.stats['total_processing_time_ms'] += processing_time
            self.stats['failed_classifications'] += 1
            
            return EnhancedClassificationResult(
                object_name=object_name,
                category='Other',
                classification='Unknown',
                confidence=0.1,
                method='fallback',
                processing_time_ms=processing_time,
                reasoning='No patterns matched and LLM unavailable'
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            self.stats['total_processing_time_ms'] += processing_time
            self.stats['failed_classifications'] += 1
            
            logger.error(f"Classification failed for '{object_name}': {e}")
            
            return EnhancedClassificationResult(
                object_name=object_name,
                category='Unknown',
                classification='Unknown',
                confidence=0.0,
                method='error',
                processing_time_ms=processing_time,
                reasoning=f'Classification error: {str(e)}'
            )
    
    def classify_batch(
        self, 
        object_names: List[str],
        contexts: Optional[List[Optional[Dict]]] = None
    ) -> List[EnhancedClassificationResult]:
        """
        Classify multiple objects efficiently using batching.
        
        Args:
            object_names: List of object names to classify
            contexts: Optional list of context dicts (same length as object_names)
            
        Returns:
            List of classification results
        """
        if not object_names:
            return []
        
        # Prepare contexts
        if contexts is None:
            contexts = [None] * len(object_names)
        elif len(contexts) != len(object_names):
            raise ValueError("contexts must be same length as object_names")
        
        results = []
        llm_requests = []
        
        # First pass: Try pattern matching and cache for all objects
        for obj_name, context in zip(object_names, contexts):
            # Check cache first
            if self.cache:
                cached_result = self.cache.get(obj_name, context)
                if cached_result:
                    result = EnhancedClassificationResult(
                        object_name=obj_name,
                        category=cached_result['category'],
                        classification=cached_result['classification'],
                        confidence=cached_result['confidence'],
                        method='cached',
                        processing_time_ms=0.0,
                        matched_pattern=cached_result.get('matched_pattern'),
                        reasoning=cached_result.get('reasoning')
                    )
                    results.append(result)
                    self.stats['cache_hits'] += 1
                    continue
            
            # Try pattern matching
            pattern_matches = self.pattern_matcher.find_category_matches(obj_name)
            
            if pattern_matches and pattern_matches[0].confidence >= self.pattern_confidence_threshold:
                # High confidence pattern match
                result = self._create_result_from_pattern(obj_name, pattern_matches[0], time.time())
                self._cache_result(obj_name, result, context)
                results.append(result)
                self.stats['pattern_matches'] += 1
            else:
                # Need LLM fallback
                if self.enable_llm:
                    request = ClassificationRequest(
                        object_name=obj_name,
                        context=context,
                        categories=self.config_manager.get_categories(),
                        request_id=f"batch_{len(llm_requests)}"
                    )
                    llm_requests.append((request, len(results)))
                    results.append(None)  # Placeholder
                else:
                    # Fallback to best pattern or default
                    if pattern_matches:
                        result = self._create_result_from_pattern(obj_name, pattern_matches[0], time.time())
                        result.fallback_reason = "LLM disabled"
                    else:
                        result = EnhancedClassificationResult(
                            object_name=obj_name,
                            category='Other',
                            classification='Unknown',
                            confidence=0.1,
                            method='fallback',
                            processing_time_ms=0.0,
                            reasoning='No patterns and LLM disabled'
                        )
                    results.append(result)
        
        # Second pass: Process LLM requests in batch
        if llm_requests and self.enable_llm:
            start_time = time.time()
            requests_only = [req for req, _ in llm_requests]
            
            batch_result = self.llm_client.classify_batch(requests_only)
            processing_time = (time.time() - start_time) * 1000
            
            # Insert LLM results back into results list
            for i, (_, result_index) in enumerate(llm_requests):
                if i < len(batch_result.results):
                    llm_result = batch_result.results[i]
                    
                    enhanced_result = EnhancedClassificationResult(
                        object_name=llm_result.object_name,
                        category=llm_result.category,
                        classification=llm_result.classification,
                        confidence=llm_result.confidence,
                        method='llm_fallback',
                        processing_time_ms=processing_time / len(llm_requests),  # Distribute time
                        reasoning=llm_result.reasoning,
                        fallback_reason="Pattern matching insufficient"
                    )
                    
                    results[result_index] = enhanced_result
                    self._cache_result(llm_result.object_name, enhanced_result, 
                                     contexts[result_index] if result_index < len(contexts) else None)
                    self.stats['llm_fallbacks'] += 1
        
        # Update statistics
        self.stats['total_classifications'] += len(object_names)
        self.stats['successful_classifications'] += len([r for r in results if r and r.confidence > 0])
        self.stats['failed_classifications'] += len([r for r in results if r and r.confidence == 0])
        
        return [r for r in results if r is not None]
    
    def enhance_detections(
        self, 
        detection_results: Dict,
        image_context: Optional[Dict] = None
    ) -> Dict:
        """
        Enhance YOLOE detection results with category classification.
        
        Args:
            detection_results: Standard YOLOE detection results
            image_context: Optional context about the image (room type, etc.)
            
        Returns:
            Enhanced detection results with classification metadata
        """
        if 'detections' not in detection_results:
            logger.warning("No detections found in results")
            return detection_results
        
        detections = detection_results['detections']
        if not detections:
            return detection_results
        
        # Extract object names and prepare contexts
        object_names = [det['class_name'] for det in detections]
        contexts = []
        
        for i, detection in enumerate(detections):
            context = {}
            if image_context:
                context.update(image_context)
            
            # Add detection-specific context
            bbox = detection.get('bbox', [])
            if len(bbox) >= 4:
                # Calculate relative position and size
                x1, y1, x2, y2 = bbox
                width = x2 - x1
                height = y2 - y1
                area = width * height
                
                context.update({
                    'bbox_area': area,
                    'bbox_width': width,
                    'bbox_height': height,
                    'confidence': detection.get('confidence', 0.0)
                })
            
            contexts.append(context)
        
        # Classify all objects
        classification_results = self.classify_batch(object_names, contexts)
        
        # Enhance original detections
        enhanced_detections = []
        for i, detection in enumerate(detections):
            enhanced_detection = detection.copy()
            
            if i < len(classification_results):
                result = classification_results[i]
                enhanced_detection.update({
                    'category': result.category,
                    'classification': result.classification,
                    'classification_confidence': result.confidence,
                    'classification_method': result.method,
                    'classification_metadata': {
                        'matched_pattern': result.matched_pattern,
                        'ambiguity_score': result.ambiguity_score,
                        'fallback_reason': result.fallback_reason,
                        'processing_time_ms': result.processing_time_ms,
                        'reasoning': result.reasoning
                    }
                })
            else:
                # Fallback classification
                enhanced_detection.update({
                    'category': 'Unknown',
                    'classification': 'Unknown',
                    'classification_confidence': 0.0,
                    'classification_method': 'error',
                    'classification_metadata': {
                        'reasoning': 'Classification processing failed'
                    }
                })
            
            enhanced_detections.append(enhanced_detection)
        
        # Create enhanced results
        enhanced_results = detection_results.copy()
        enhanced_results['detections'] = enhanced_detections
        
        # Add classification summary
        enhanced_results['classification_summary'] = self._create_classification_summary(classification_results)
        
        return enhanced_results
    
    def _create_result_from_pattern(
        self, 
        object_name: str, 
        match: CategoryMatch, 
        start_time: float
    ) -> EnhancedClassificationResult:
        """Create result from pattern match."""
        processing_time = (time.time() - start_time) * 1000
        self.stats['total_processing_time_ms'] += processing_time
        
        return EnhancedClassificationResult(
            object_name=object_name,
            category=match.category,
            classification=match.classification,
            confidence=match.confidence,
            method='pattern_match',
            processing_time_ms=processing_time,
            matched_pattern=match.matched_pattern
        )
    
    def _classify_with_llm(
        self, 
        object_name: str, 
        context: Optional[Dict],
        start_time: float,
        fallback_reason: str
    ) -> EnhancedClassificationResult:
        """Classify using LLM fallback."""
        try:
            categories = self.config_manager.get_categories()
            llm_result = self.llm_client.classify_single(object_name, categories, context)
            
            processing_time = (time.time() - start_time) * 1000
            self.stats['total_processing_time_ms'] += processing_time
            
            return EnhancedClassificationResult(
                object_name=object_name,
                category=llm_result.category,
                classification=llm_result.classification,
                confidence=llm_result.confidence,
                method='llm_fallback',
                processing_time_ms=processing_time,
                reasoning=llm_result.reasoning,
                fallback_reason=fallback_reason
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            self.stats['total_processing_time_ms'] += processing_time
            
            return EnhancedClassificationResult(
                object_name=object_name,
                category='Unknown',
                classification='Unknown',
                confidence=0.0,
                method='llm_error',
                processing_time_ms=processing_time,
                reasoning=f'LLM classification failed: {str(e)}',
                fallback_reason=fallback_reason
            )
    
    def _calculate_ambiguity(self, matches: List[CategoryMatch]) -> float:
        """Calculate ambiguity score based on pattern matches."""
        if len(matches) <= 1:
            return 0.0
        
        # Compare top two matches
        if len(matches) >= 2:
            top_confidence = matches[0].confidence
            second_confidence = matches[1].confidence
            
            # Ambiguity is higher when top two are close
            diff = top_confidence - second_confidence
            return max(0.0, 1.0 - (diff * 2))  # Scale so 0.5 diff = 0 ambiguity
        
        return 0.0
    
    def _cache_result(
        self, 
        object_name: str, 
        result: EnhancedClassificationResult, 
        context: Optional[Dict]
    ):
        """Cache classification result."""
        if not self.cache:
            return
        
        cache_data = {
            'category': result.category,
            'classification': result.classification,
            'confidence': result.confidence,
            'method': result.method,
            'matched_pattern': result.matched_pattern,
            'reasoning': result.reasoning
        }
        
        self.cache.set(object_name, cache_data, context)
    
    def _create_classification_summary(self, results: List[EnhancedClassificationResult]) -> Dict:
        """Create summary statistics for classification results."""
        if not results:
            return {}
        
        categories = {}
        classifications = {}
        methods = {}
        
        total_confidence = 0.0
        
        for result in results:
            # Count categories
            categories[result.category] = categories.get(result.category, 0) + 1
            
            # Count classifications
            classifications[result.classification] = classifications.get(result.classification, 0) + 1
            
            # Count methods
            methods[result.method] = methods.get(result.method, 0) + 1
            
            total_confidence += result.confidence
        
        return {
            'total_objects': len(results),
            'average_confidence': total_confidence / len(results),
            'categories': categories,
            'classifications': classifications,
            'methods': methods,
            'high_confidence_count': len([r for r in results if r.confidence >= 0.8]),
            'low_confidence_count': len([r for r in results if r.confidence < 0.5])
        }
    
    def get_statistics(self) -> Dict:
        """Get comprehensive classification statistics."""
        base_stats = self.stats.copy()
        
        # Add derived statistics
        total_classifications = base_stats['total_classifications']
        if total_classifications > 0:
            base_stats['success_rate'] = (base_stats['successful_classifications'] / total_classifications) * 100
            base_stats['average_processing_time_ms'] = base_stats['total_processing_time_ms'] / total_classifications
            base_stats['pattern_match_rate'] = (base_stats['pattern_matches'] / total_classifications) * 100
            base_stats['llm_fallback_rate'] = (base_stats['llm_fallbacks'] / total_classifications) * 100
        else:
            base_stats.update({
                'success_rate': 0.0,
                'average_processing_time_ms': 0.0,
                'pattern_match_rate': 0.0,
                'llm_fallback_rate': 0.0
            })
        
        # Add cache statistics if available
        if self.cache:
            cache_stats = self.cache.get_statistics()
            base_stats['cache'] = cache_stats
        
        # Add LLM statistics if available
        if self.llm_client:
            llm_stats = self.llm_client.get_statistics()
            base_stats['llm'] = llm_stats
        
        # Add configuration info
        base_stats['config'] = self.config_manager.get_config_summary()
        
        return base_stats
    
    def reset_statistics(self):
        """Reset all statistics."""
        self.stats = {
            'total_classifications': 0,
            'pattern_matches': 0,
            'llm_fallbacks': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'total_processing_time_ms': 0.0,
            'successful_classifications': 0,
            'failed_classifications': 0
        }
        
        if self.cache:
            self.cache.clear()
        
        if self.llm_client:
            self.llm_client.reset_statistics()
        
        logger.info("All statistics reset")
    
    def optimize_performance(self):
        """Run performance optimization tasks."""
        if self.cache:
            self.cache.optimize()
        
        logger.info("Performance optimization completed")