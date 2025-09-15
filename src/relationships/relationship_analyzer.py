"""
Main relationship analyzer that orchestrates the entire relationship detection pipeline.

*** IMPORTANT: This is NOT the UI grouping system ***

This module coordinates SPATIAL CONTAINMENT analysis only (e.g., finding when objects 
are physically inside other objects). It does NOT create the categorical groups you 
see in the UI like "Cabinetry (7 items)".

For UI categorical grouping, see: web_app_cropped.py -> classify_objects() function

This module coordinates spatial analysis, hierarchy building, and other relationship
detection components to provide a unified interface for relationship analysis.
"""

import time
import yaml
import logging
from pathlib import Path
from typing import Dict, List, Union, Optional, Any
import numpy as np

from .models import (
    DetectionWithRelationships, 
    ObjectHierarchy, 
    RelationshipAnalysisResult,
    convert_detections_to_enhanced,
    convert_enhanced_to_detections
)
from .spatial_analyzer import SpatialAnalyzer
from .hierarchy_builder import HierarchyBuilder

logger = logging.getLogger(__name__)


class RelationshipAnalyzer:
    """
    Main orchestrator for relationship analysis pipeline.
    
    This class coordinates all relationship detection components and provides
    a unified interface for analyzing parent-child relationships in detection results.
    """
    
    def __init__(self, config: Optional[Dict] = None, config_path: Optional[str] = None):
        """
        Initialize relationship analyzer.
        
        Args:
            config: Configuration dictionary (overrides config_path)
            config_path: Path to YAML configuration file
        """
        # Load configuration
        self.config = self._load_config(config, config_path)
        
        # Initialize components based on configuration
        self.spatial_analyzer = self._init_spatial_analyzer()
        self.hierarchy_builder = self._init_hierarchy_builder()
        
        # Phase 2 components (initialized as None in Phase 1)
        self.visual_analyzer = None
        self.semantic_analyzer = None
        
        # Performance tracking
        self.analysis_stats = {
            'total_analyses': 0,
            'successful_analyses': 0,
            'failed_analyses': 0,
            'average_processing_time': 0.0,
            'total_relationships_found': 0
        }
        
        logger.info(f"RelationshipAnalyzer initialized with {self._get_enabled_components()} enabled")
    
    def analyze(self, detection_results: Dict, image: Optional[np.ndarray] = None) -> Dict:
        """
        Main analysis method that processes detection results and adds relationship information.
        
        Args:
            detection_results: Detection results from YOLOEDetector
            image: Optional input image for visual analysis (Phase 2)
            
        Returns:
            Enhanced detection results with relationship information
        """
        start_time = time.time()
        self.analysis_stats['total_analyses'] += 1
        
        try:
            # Extract detections
            detections = detection_results.get('detections', [])
            
            # Early exit conditions
            if not self._should_analyze(detections):
                logger.debug("Skipping relationship analysis due to early exit conditions")
                return detection_results
            
            logger.debug(f"Starting relationship analysis for {len(detections)} objects")
            
            # Convert to enhanced format
            enhanced_detections = convert_detections_to_enhanced(detections)
            
            # Phase 1: Spatial Analysis
            spatial_scores = {}
            if self.config['relationships']['spatial_analysis'].get('enabled', True):
                spatial_scores = self.spatial_analyzer.analyze_relationships(enhanced_detections)
                logger.debug(f"Spatial analysis found {len(spatial_scores)} potential relationships")
            
            # Phase 2: Visual Analysis (if enabled and image provided)
            visual_scores = {}
            if (self.visual_analyzer and 
                image is not None and 
                self.config['relationships']['visual_analysis'].get('enabled', False)):
                visual_scores = self.visual_analyzer.analyze_visual_similarity(enhanced_detections, image)
                logger.debug(f"Visual analysis found {len(visual_scores)} visual similarities")
            
            # Phase 2: Semantic Analysis (if enabled)
            semantic_scores = {}
            if (self.semantic_analyzer and 
                self.config['relationships']['semantic_analysis'].get('enabled', False)):
                semantic_scores = self.semantic_analyzer.analyze_semantic_relationships(enhanced_detections)
                logger.debug(f"Semantic analysis found {len(semantic_scores)} semantic relationships")
            
            # Combine evidence and build hierarchy
            hierarchy = self._build_combined_hierarchy(
                enhanced_detections, spatial_scores, visual_scores, semantic_scores
            )
            
            # Convert back to standard format with relationship information
            enhanced_detection_dicts = convert_enhanced_to_detections(hierarchy.all_objects.values())
            
            # Update original detection results
            enhanced_results = detection_results.copy()
            enhanced_results['detections'] = enhanced_detection_dicts
            enhanced_results['relationships'] = self._create_relationship_metadata(hierarchy)
            
            # Update statistics
            processing_time = time.time() - start_time
            self._update_stats(hierarchy, processing_time, True)
            
            logger.info(f"Relationship analysis completed in {processing_time:.3f}s: "
                       f"{len(hierarchy.relationships)} relationships found")
            
            return enhanced_results
            
        except Exception as e:
            processing_time = time.time() - start_time
            self._update_stats(None, processing_time, False)
            
            logger.error(f"Relationship analysis failed after {processing_time:.3f}s: {e}")
            
            # Handle error based on configuration
            if self.config['relationships']['fallback_behavior']['on_error'] == 'continue':
                logger.warning("Continuing with original results due to relationship analysis failure")
                return detection_results
            elif self.config['relationships']['fallback_behavior']['on_error'] == 'skip':
                logger.info("Skipping relationship analysis due to error")
                return detection_results
            else:
                raise  # Re-raise the exception
    
    def analyze_enhanced(self, detections: List[Union[Dict, DetectionWithRelationships]], 
                        image: Optional[np.ndarray] = None) -> RelationshipAnalysisResult:
        """
        Enhanced analysis method that returns detailed analysis results.
        
        Args:
            detections: List of detection objects or dictionaries
            image: Optional input image for visual analysis
            
        Returns:
            RelationshipAnalysisResult with detailed analysis information
        """
        start_time = time.time()
        
        try:
            # Convert to enhanced format
            if detections and isinstance(detections[0], dict):
                enhanced_detections = convert_detections_to_enhanced(detections)
            else:
                enhanced_detections = detections
            
            # Perform analysis
            spatial_scores = self.spatial_analyzer.analyze_relationships(enhanced_detections)
            
            # Build hierarchy
            hierarchy = self.hierarchy_builder.build_hierarchy(enhanced_detections, spatial_scores)
            
            # Create result
            processing_time = time.time() - start_time
            result = RelationshipAnalysisResult(
                hierarchy=hierarchy,
                analysis_metadata={
                    'processing_time': processing_time,
                    'spatial_relationships': len(spatial_scores),
                    'components_used': self._get_enabled_components(),
                    'configuration': self.config['relationships']
                },
                processing_time=processing_time,
                success=True
            )
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            return RelationshipAnalysisResult(
                hierarchy=ObjectHierarchy([], {}, [], {}),
                processing_time=processing_time,
                success=False,
                error_message=str(e)
            )
    
    def _should_analyze(self, detections: List[Dict]) -> bool:
        """
        Check if relationship analysis should be performed.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            True if analysis should proceed
        """
        try:
            # Check object count limits
            max_objects = self.config['relationships']['performance']['max_objects']
            if len(detections) > max_objects:
                logger.warning(f"Skipping analysis: {len(detections)} objects exceeds limit of {max_objects}")
                return False
        except (KeyError, TypeError):
            # Use default if config is invalid
            if len(detections) > 50:
                logger.warning(f"Skipping analysis: {len(detections)} objects exceeds default limit of 50")
                return False
        
        # Need at least 2 objects for relationships
        if len(detections) < 2:
            logger.debug("Skipping analysis: less than 2 objects detected")
            return False
        
        try:
            # Check if relationships are enabled
            if not self.config['relationships'].get('enabled_by_default', False):
                logger.debug("Skipping analysis: relationships disabled by default")
                return False
        except (KeyError, TypeError) as e:
            # Default to enabled if config is invalid
            logger.warning(f"Invalid relationship config, defaulting to enabled: {e}")
            pass
        
        return True
    
    def _build_combined_hierarchy(self, 
                                 detections: List[DetectionWithRelationships],
                                 spatial_scores: Dict, 
                                 visual_scores: Dict, 
                                 semantic_scores: Dict) -> ObjectHierarchy:
        """
        Build hierarchy combining evidence from all analyzers.
        
        Args:
            detections: List of detection objects
            spatial_scores: Spatial relationship scores
            visual_scores: Visual similarity scores
            semantic_scores: Semantic relationship scores
            
        Returns:
            ObjectHierarchy with combined analysis
        """
        # For Phase 1, only use spatial scores
        # Phase 2 will implement evidence combination
        combined_scores = spatial_scores.copy()
        
        # TODO Phase 2: Implement evidence combination
        # weights = self.config['relationships']['hierarchy']['evidence_weights']
        # combined_scores = self._combine_evidence_scores(
        #     spatial_scores, visual_scores, semantic_scores, weights
        # )
        
        return self.hierarchy_builder.build_hierarchy(detections, combined_scores)
    
    def _combine_evidence_scores(self, spatial: Dict, visual: Dict, semantic: Dict, weights: Dict) -> Dict:
        """
        Combine evidence from multiple analyzers (Phase 2).
        
        Args:
            spatial: Spatial relationship scores
            visual: Visual similarity scores  
            semantic: Semantic relationship scores
            weights: Evidence weights from configuration
            
        Returns:
            Combined relationship scores
        """
        # TODO: Implement in Phase 2
        combined = {}
        
        # Get all unique object pairs
        all_pairs = set(spatial.keys()) | set(visual.keys()) | set(semantic.keys())
        
        for pair in all_pairs:
            spatial_score = spatial.get(pair, 0.0)
            visual_score = visual.get(pair, 0.0)
            semantic_score = semantic.get(pair, 0.0)
            
            # Weighted combination
            combined_score = (
                spatial_score * weights.get('spatial', 0.5) +
                visual_score * weights.get('visual', 0.2) +
                semantic_score * weights.get('semantic', 0.3)
            )
            
            # Boost score if multiple evidence sources agree
            evidence_count = sum([
                spatial_score > 0.5,
                visual_score > 0.5,
                semantic_score > 0.5
            ])
            
            if evidence_count >= 2:
                combined_score *= 1.2  # 20% boost for agreement
            
            combined[pair] = min(1.0, combined_score)  # Cap at 1.0
        
        return combined
    
    def _create_relationship_metadata(self, hierarchy: ObjectHierarchy) -> Dict:
        """
        Create metadata dictionary for relationship results.
        
        Args:
            hierarchy: ObjectHierarchy to extract metadata from
            
        Returns:
            Dictionary with relationship metadata
        """
        return {
            'total_objects': len(hierarchy.all_objects),
            'root_objects': hierarchy.get_root_objects(),
            'total_relationships': len(hierarchy.relationships),
            'hierarchy_levels': hierarchy.get_max_depth(),
            'objects_with_parents': len([obj for obj in hierarchy.all_objects.values() if obj.parent_id]),
            'objects_with_children': len([obj for obj in hierarchy.all_objects.values() if obj.children_ids]),
            'analysis_components': self._get_enabled_components(),
            'confidence_threshold': self.hierarchy_builder.confidence_threshold
        }
    
    def _update_stats(self, hierarchy: Optional[ObjectHierarchy], processing_time: float, success: bool):
        """
        Update analysis statistics.
        
        Args:
            hierarchy: ObjectHierarchy result (None if failed)
            processing_time: Time taken for analysis
            success: Whether analysis succeeded
        """
        if success:
            self.analysis_stats['successful_analyses'] += 1
            if hierarchy:
                self.analysis_stats['total_relationships_found'] += len(hierarchy.relationships)
        else:
            self.analysis_stats['failed_analyses'] += 1
        
        # Update average processing time
        total_analyses = self.analysis_stats['total_analyses']
        current_avg = self.analysis_stats['average_processing_time']
        self.analysis_stats['average_processing_time'] = (
            (current_avg * (total_analyses - 1) + processing_time) / total_analyses
        )
    
    def _load_config(self, config: Optional[Dict], config_path: Optional[str]) -> Dict:
        """
        Load configuration from dictionary or file.
        
        Args:
            config: Configuration dictionary
            config_path: Path to configuration file
            
        Returns:
            Loaded configuration dictionary
        """
        if config is not None:
            logger.debug("Using provided configuration dictionary")
            return config
        
        # Try provided config path
        if config_path:
            config_file = Path(config_path)
        else:
            # Try default config path
            config_file = Path(__file__).parent.parent.parent / 'config' / 'relationships.yaml'
        
        if config_file.exists():
            logger.debug(f"Loading configuration from {config_file}")
            with open(config_file, 'r') as f:
                return yaml.safe_load(f)
        else:
            logger.warning(f"Configuration file not found: {config_file}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Get default configuration when no config file is available."""
        return {
            'relationships': {
                'enabled_by_default': False,
                'spatial_analysis': {
                    'enabled': True,
                    'containment_threshold': 0.75,
                    'proximity_threshold': 50,
                    'size_ratio_min': 0.1,
                    'size_ratio_max': 0.8,
                    'alignment_threshold': 0.3
                },
                'visual_analysis': {
                    'enabled': False,
                    'similarity_threshold': 0.6
                },
                'semantic_analysis': {
                    'enabled': False,
                    'fuzzy_matching': True
                },
                'hierarchy': {
                    'max_depth': 3,
                    'confidence_threshold': 0.5,
                    'evidence_weights': {
                        'spatial': 1.0,
                        'visual': 0.0,
                        'semantic': 0.0
                    }
                },
                'performance': {
                    'max_objects': 50,
                    'timeout_seconds': 5,
                    'memory_limit_mb': 500
                },
                'fallback_behavior': {
                    'on_error': 'continue',
                    'log_level': 'WARNING'
                }
            }
        }
    
    def _init_spatial_analyzer(self) -> SpatialAnalyzer:
        """Initialize spatial analyzer from configuration."""
        try:
            spatial_config = self.config['relationships']['spatial_analysis']
            return SpatialAnalyzer(
                containment_threshold=spatial_config.get('containment_threshold', 0.75),
                proximity_threshold=spatial_config.get('proximity_threshold', 50),
                size_ratio_min=spatial_config.get('size_ratio_min', 0.1),
                size_ratio_max=spatial_config.get('size_ratio_max', 0.8),
                alignment_threshold=spatial_config.get('alignment_threshold', 0.3)
            )
        except (KeyError, TypeError) as e:
            logger.warning(f"Invalid spatial analysis config, using defaults: {e}")
            return SpatialAnalyzer()
    
    def _init_hierarchy_builder(self) -> HierarchyBuilder:
        """Initialize hierarchy builder from configuration."""
        try:
            hierarchy_config = self.config['relationships']['hierarchy']
            return HierarchyBuilder(
                max_depth=hierarchy_config.get('max_depth', 3),
                confidence_threshold=hierarchy_config.get('confidence_threshold', 0.5)
            )
        except (KeyError, TypeError) as e:
            logger.warning(f"Invalid hierarchy config, using defaults: {e}")
            return HierarchyBuilder()
    
    def _get_enabled_components(self) -> List[str]:
        """Get list of enabled analysis components."""
        components = []
        
        try:
            if self.config['relationships']['spatial_analysis'].get('enabled', True):
                components.append('spatial')
        except (KeyError, TypeError):
            components.append('spatial')  # Default to enabled
        
        try:
            if (self.visual_analyzer and 
                self.config['relationships']['visual_analysis'].get('enabled', False)):
                components.append('visual')
        except (KeyError, TypeError):
            pass
        
        try:
            if (self.semantic_analyzer and 
                self.config['relationships']['semantic_analysis'].get('enabled', False)):
                components.append('semantic')
        except (KeyError, TypeError):
            pass
        
        return components
    
    def get_statistics(self) -> Dict:
        """
        Get analysis statistics.
        
        Returns:
            Dictionary with analysis statistics
        """
        return self.analysis_stats.copy()
    
    def reset_statistics(self):
        """Reset analysis statistics."""
        self.analysis_stats = {
            'total_analyses': 0,
            'successful_analyses': 0,
            'failed_analyses': 0,
            'average_processing_time': 0.0,
            'total_relationships_found': 0
        }
        logger.info("Analysis statistics reset")
    
    def update_config(self, new_config: Dict):
        """
        Update configuration and reinitialize components.
        
        Args:
            new_config: New configuration dictionary
        """
        self.config = new_config
        
        # Reinitialize components
        self.spatial_analyzer = self._init_spatial_analyzer()
        self.hierarchy_builder = self._init_hierarchy_builder()
        
        logger.info("Configuration updated and components reinitialized")