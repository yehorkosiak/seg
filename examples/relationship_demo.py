#!/usr/bin/env python3
"""
Relationship Detection Demo

Demonstrates the parent-child relationship detection system using the enhanced
YOLOEDetector and Visualizer. This example shows how to detect objects and
their hierarchical relationships in images.

Usage:
    python examples/relationship_demo.py --image path/to/image.jpg
    python examples/relationship_demo.py --image "Kitchen Room Scan 1.jpg" --config config/relationships.yaml
"""

import argparse
import logging
from pathlib import Path
import sys

# Add src to path for imports
src_path = str(Path(__file__).parent.parent / 'src')
sys.path.insert(0, src_path)

# Change to src directory to fix relative imports
import os
os.chdir(src_path)

from yoloe_detector import YOLOEDetector
from visualizer import Visualizer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description='Parent-Child Relationship Detection Demo')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--output', help='Output path for visualization (optional)')
    parser.add_argument('--config', help='Path to relationship configuration file')
    parser.add_argument('--model-size', default='s', choices=['s', 'm', 'l'], help='Model size')
    parser.add_argument('--model-version', default='v8', choices=['v8', '11'], help='Model version')
    parser.add_argument('--confidence', type=float, default=0.3, help='Detection confidence threshold')
    parser.add_argument('--no-relationships', action='store_true', help='Disable relationship detection')
    parser.add_argument('--show-summary', action='store_true', help='Show detection summary')
    
    args = parser.parse_args()
    
    # Validate input image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image file not found: {image_path}")
        return 1
    
    try:
        # Initialize detector with relationship analysis
        logger.info("Initializing YOLOE detector...")
        detector = YOLOEDetector(
            model_size=args.model_size,
            model_version=args.model_version,
            confidence_threshold=args.confidence,
            enable_relationships=not args.no_relationships,
            relationship_config=args.config
        )
        
        # Print model information
        model_info = detector.get_model_info()
        logger.info(f"Model: {model_info['model_key']}")
        logger.info(f"Device: {model_info['device']}")
        logger.info(f"Relationships enabled: {model_info['enable_relationships']}")
        
        # Run detection
        logger.info(f"Processing image: {image_path}")
        results = detector.detect_image(str(image_path))
        
        # Print detection results
        detections = results['detections']
        logger.info(f"Found {len(detections)} objects")
        
        # Print relationship information if available
        if 'relationships' in results:
            rel_metadata = results['relationships']
            logger.info(f"Relationship analysis completed:")
            logger.info(f"  Total relationships: {rel_metadata.get('total_relationships', 0)}")
            logger.info(f"  Parent objects: {rel_metadata.get('objects_with_children', 0)}")
            logger.info(f"  Child objects: {rel_metadata.get('objects_with_parents', 0)}")
            logger.info(f"  Hierarchy depth: {rel_metadata.get('hierarchy_levels', 0)}")
            
            # Print individual object relationships
            for detection in detections:
                if detection.get('parent_id'):
                    rel_conf = detection.get('relationship_confidence', 0.0)
                    logger.info(f"  {detection['class_name']} (ID: {detection['id']}) "
                              f"→ parent: {detection['parent_id']} (confidence: {rel_conf:.3f})")
        
        # Initialize visualizer with relationship support
        logger.info("Creating visualization...")
        visualizer = Visualizer(
            show_relationships=not args.no_relationships,
            relationship_line_thickness=3,
            relationship_confidence_labels=True
        )
        
        # Create visualization
        visualization = visualizer.visualize_detections(
            image_path,
            results,
            include_legend=True,
            include_info_panel=True,
            include_histogram=len(detections) > 1,
            show_relationships=not args.no_relationships
        )
        
        # Save visualization
        if args.output:
            output_path = Path(args.output)
        else:
            output_path = image_path.parent / f"{image_path.stem}_relationships{image_path.suffix}"
        
        success = visualizer.image_processor.save_image(visualization, str(output_path))
        if success:
            logger.info(f"Visualization saved to: {output_path}")
        else:
            logger.error(f"Failed to save visualization to: {output_path}")
            return 1
        
        # Create summary if requested
        if args.show_summary:
            summary_path = image_path.parent / f"{image_path.stem}_summary.png"
            summary = visualizer.create_detection_summary(results)
            success = visualizer.image_processor.save_image(summary, str(summary_path))
            if success:
                logger.info(f"Summary saved to: {summary_path}")
        
        # Print detailed detection information
        logger.info("\nDetailed Detection Results:")
        logger.info("-" * 50)
        for i, detection in enumerate(detections):
            logger.info(f"Object {i+1}:")
            logger.info(f"  Class: {detection['class_name']}")
            logger.info(f"  Confidence: {detection['confidence']:.3f}")
            logger.info(f"  Bounding Box: {detection['bbox']}")
            
            if 'id' in detection:
                logger.info(f"  ID: {detection['id']}")
            
            if detection.get('parent_id'):
                logger.info(f"  Parent ID: {detection['parent_id']}")
                logger.info(f"  Relationship Confidence: {detection.get('relationship_confidence', 0.0):.3f}")
            
            if detection.get('children_ids'):
                logger.info(f"  Children IDs: {detection['children_ids']}")
            
            logger.info("")
        
        logger.info("Demo completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())