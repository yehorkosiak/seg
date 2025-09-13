#!/usr/bin/env python3
"""
Spatial Recognition Demo - Natural Visual-Spatial Object Matching

This demo showcases the new spatial recognition system that eliminates
numbered correlations in favor of natural visual-spatial matching.

Key Features Demonstrated:
- Clean scene analysis without visual noise
- Spatial positioning and landmark detection  
- Natural language spatial descriptions
- GPT Vision spatial reasoning
- A/B testing between spatial and numbered approaches
- Performance metrics and comparison

Usage:
    python spatial_recognition_demo.py --image path/to/image.jpg [--enable-ab-testing]
"""

import sys
import os
import argparse
import logging
from pathlib import Path

# Add the src directory to the path so we can import our modules
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from vision.spatial_location_analyzer import SpatialLocationAnalyzer, SpatialAnalysisConfig
from vision.clean_grid_context_analyzer import CleanGridContextAnalyzer, CleanGridConfig
from vision.spatial_config import SpatialConfigManager, AnalysisApproach
import cv2
import numpy as np
import time

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MockObject:
    """Mock object for demonstration purposes"""
    def __init__(self, bbox, yoloe_class, confidence, original_index):
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.yoloe_class = yoloe_class
        self.yoloe_confidence = confidence
        self.original_yoloe_index = original_index


def create_demo_objects() -> list:
    """Create mock objects for demonstration"""
    return [
        MockObject([100, 50, 200, 120], "toaster", 0.85, 0),
        MockObject([250, 60, 350, 130], "coffee_maker", 0.78, 1), 
        MockObject([50, 200, 150, 280], "mat", 0.92, 2),
        MockObject([400, 45, 500, 140], "blender", 0.81, 3),
        MockObject([300, 180, 400, 250], "bowl", 0.89, 4),
        MockObject([150, 300, 250, 400], "shoe", 0.73, 5)
    ]


def demonstrate_spatial_analysis(image_path: str, enable_ab_testing: bool = False):
    """
    Demonstrate the spatial recognition system
    
    Args:
        image_path: Path to input image
        enable_ab_testing: Whether to enable A/B testing
    """
    logger.info("🎯 Starting Spatial Recognition Demo")
    
    # Load image
    if not os.path.exists(image_path):
        logger.error(f"Image not found: {image_path}")
        return
        
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return
        
    height, width = image.shape[:2]
    logger.info(f"📸 Loaded image: {width}x{height}")
    
    # Create demo objects (in real scenario, these would come from YOLOE)
    objects = create_demo_objects()
    logger.info(f"🎯 Created {len(objects)} demo objects for analysis")
    
    # Configure spatial analysis
    clean_config = CleanGridConfig(
        enable_spatial_matching=True,
        fallback_to_numbered=True,
        spatial_description_detail="medium",
        spatial_confidence_threshold=0.7,
        save_debug_images=True
    )
    
    # Initialize configuration manager for A/B testing
    config_manager = SpatialConfigManager(enable_persistence=True)
    if enable_ab_testing:
        config_manager.testing_config.enable_a_b_testing = True
        config_manager.testing_config.test_traffic_percentage = 50.0
        logger.info("📊 A/B testing enabled: 50% spatial, 50% numbered")
    
    # Initialize spatial analyzer
    spatial_config = SpatialAnalysisConfig(
        enable_landmark_detection=True,
        enable_distinctive_features=True,
        enable_relative_sizing=True
    )
    spatial_analyzer = SpatialLocationAnalyzer(spatial_config)
    
    # Demonstrate spatial positioning analysis
    logger.info("🔍 Analyzing spatial positions...")
    for i, obj in enumerate(objects):
        spatial_pos = spatial_analyzer.analyze_object_location(
            obj, (width, height), objects
        )
        
        description = spatial_analyzer.generate_spatial_description(
            spatial_pos, 
            include_landmarks=True,
            include_features=True,
            detail_level="detailed"
        )
        
        logger.info(f"  Object {i+1} ({obj.yoloe_class}): {description}")
    
    # Mock scene context (in real scenario, this would come from scene analysis)
    scene_context = {
        'scene_type': 'kitchen',
        'description': 'Modern kitchen with countertops, appliances, and floor area',
        'activity': 'cooking and food preparation',
        'spatial_landmarks': 'counter, sink, floor area',
        'layout_zones': 'cooking area, prep area, floor space',
        'context_clues': 'Kitchen appliances and utensils visible'
    }
    
    # Demonstrate approach selection
    if enable_ab_testing:
        use_spatial, reason = config_manager.should_use_spatial_approach()
        logger.info(f"🎲 Approach selection: {'Spatial' if use_spatial else 'Numbered'} ({reason})")
    else:
        use_spatial = True
        logger.info("🎯 Using spatial approach (A/B testing disabled)")
    
    # Simulate analysis timing
    start_time = time.time()
    
    # Mock successful analysis (in real scenario, this would call GPT Vision API)
    success = True
    confidence_score = 0.87
    processing_time = time.time() - start_time
    
    # Record results for performance tracking
    approach = AnalysisApproach.SPATIAL if use_spatial else AnalysisApproach.NUMBERED
    config_manager.record_analysis_result(
        approach=approach,
        processing_time=processing_time,
        objects_processed=len(objects),
        success=success,
        confidence_score=confidence_score,
        fallback_used=False
    )
    
    logger.info(f"✅ Analysis completed in {processing_time:.3f}s")
    logger.info(f"📊 Confidence score: {confidence_score:.3f}")
    
    # Show performance summary
    summary = config_manager.get_performance_summary()
    logger.info("📈 Performance Summary:")
    
    for approach_name, metrics in [('spatial', 'spatial_metrics'), ('numbered', 'numbered_metrics')]:
        approach_metrics = summary[metrics]
        if approach_metrics['total_calls'] > 0:
            logger.info(f"  {approach_name.title()} Approach:")
            logger.info(f"    Calls: {approach_metrics['total_calls']}")
            logger.info(f"    Success Rate: {approach_metrics['success_rate']:.3f}")
            logger.info(f"    Avg Time: {approach_metrics['avg_processing_time']:.3f}s")
            logger.info(f"    Avg Confidence: {approach_metrics['avg_confidence']:.3f}")
    
    if 'comparison' in summary:
        comp = summary['comparison']
        logger.info("🔄 Comparison Analysis:")
        logger.info(f"  Accuracy Improvement: {comp['accuracy_improvement']:.3f}")
        logger.info(f"  Performance Improvement: {comp['performance_improvement']:.3f}")
        logger.info(f"  Recommended: {comp['recommended_approach']}")
        logger.info(f"  Reason: {comp['recommendation_reason']}")


def main():
    """Main demo function"""
    parser = argparse.ArgumentParser(description='Spatial Recognition Demo')
    parser.add_argument('--image', '-i', required=True, help='Path to input image')
    parser.add_argument('--enable-ab-testing', '-ab', action='store_true',
                       help='Enable A/B testing between spatial and numbered approaches')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        demonstrate_spatial_analysis(args.image, args.enable_ab_testing)
        logger.info("🎯 Demo completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Demo interrupted by user")
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        raise


if __name__ == "__main__":
    main()