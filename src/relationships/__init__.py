"""
Relationship analysis module for SegmentationPH.

This module provides parent-child relationship detection capabilities
for object detection results, enabling hierarchical understanding of
detected objects in images.

Key Components:
    - RelationshipAnalyzer: Main orchestrator for relationship analysis
    - SpatialAnalyzer: Spatial relationship detection
    - VisualAnalyzer: Visual similarity analysis
    - SemanticRulesEngine: Semantic relationship rules
    - HierarchyBuilder: Multi-level hierarchy construction

Usage:
    from src.relationships import RelationshipAnalyzer
    
    analyzer = RelationshipAnalyzer()
    enhanced_results = analyzer.analyze(detection_results, image)
"""

from .relationship_analyzer import RelationshipAnalyzer
from .spatial_analyzer import SpatialAnalyzer
from .hierarchy_builder import HierarchyBuilder

# Optional imports with graceful fallback
try:
    from .visual_analyzer import VisualAnalyzer
    VISUAL_ANALYSIS_AVAILABLE = True
except ImportError:
    VISUAL_ANALYSIS_AVAILABLE = False

try:
    from .semantic_rules import SemanticRulesEngine
    SEMANTIC_ANALYSIS_AVAILABLE = True
except ImportError:
    SEMANTIC_ANALYSIS_AVAILABLE = False

__all__ = [
    'RelationshipAnalyzer',
    'SpatialAnalyzer',
    'HierarchyBuilder'
]

# Add optional exports if available
if VISUAL_ANALYSIS_AVAILABLE:
    __all__.append('VisualAnalyzer')

if SEMANTIC_ANALYSIS_AVAILABLE:
    __all__.append('SemanticRulesEngine')

# Version and compatibility info
__version__ = '1.0.0'
__compatible_with__ = ['yoloe_detector>=1.1.0']

# Integration status
DETECTOR_INTEGRATION_AVAILABLE = True