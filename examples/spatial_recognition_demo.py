#!/usr/bin/env python3
"""
Spatial Recognition Demo

Advanced demonstration of the spatial relationship analysis system showing
detailed spatial metrics, hierarchy analysis, and configuration customization.

Usage:
    python examples/spatial_recognition_demo.py --image path/to/image.jpg
    python examples/spatial_recognition_demo.py --image "Kitchen Room Scan 1.jpg" --preset kitchen_inventory
"""

import argparse
import logging
import json
from pathlib import Path
import sys
from typing import Dict, List

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from yoloe_detector import YOLOEDetector
from visualizer import Visualizer
from relationships import RelationshipAnalyzer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_custom_config(preset: str = "general_purpose") -> Dict:
    """Create custom configuration based on preset."""
    
    base_config = {
        'relationships': {
            'enabled_by_default': True,
            'spatial_analysis': {
                'enabled': True,
                'containment_threshold': 0.75,
                'proximity_threshold': 50,
                'size_ratio_min': 0.1,
                'size_ratio_max': 0.8,
                'alignment_threshold': 0.3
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
                'timeout_seconds': 5
            },
            'fallback_behavior': {
                'on_error': 'continue'
            }
        }
    }
    
    if preset == "kitchen_inventory":
        # Optimized for kitchen cabinetry and appliances
        base_config['relationships']['spatial_analysis'].update({
            'containment_threshold': 0.8,  # Higher threshold for clear containment
            'size_ratio_min': 0.05,        # Allow smaller hardware components
            'size_ratio_max': 0.9,         # Allow larger components like drawers
            'proximity_threshold': 75      # Larger threshold for kitchen layouts
        })
        base_config['relationships']['hierarchy']['max_depth'] = 4
        
    elif preset == "office_furniture":
        # Optimized for office furniture and equipment
        base_config['relationships']['spatial_analysis'].update({
            'containment_threshold': 0.7,   # Slightly lower for varied furniture
            'proximity_threshold': 100,     # Larger threshold for office layouts
            'size_ratio_min': 0.08,
            'size_ratio_max': 0.85
        })
        base_config['relationships']['hierarchy']['max_depth'] = 4
        
    elif preset == "strict_containment":
        # Very strict containment detection
        base_config['relationships']['spatial_analysis'].update({
            'containment_threshold': 0.9,
            'size_ratio_min': 0.15,
            'size_ratio_max': 0.7
        })
        base_config['relationships']['hierarchy']['confidence_threshold'] = 0.7
        
    elif preset == "loose_detection":
        # More permissive relationship detection
        base_config['relationships']['spatial_analysis'].update({
            'containment_threshold': 0.6,
            'proximity_threshold': 100,
            'size_ratio_min': 0.05,
            'size_ratio_max': 0.95
        })
        base_config['relationships']['hierarchy']['confidence_threshold'] = 0.3
    
    return base_config


def analyze_spatial_relationships(detections: List[Dict]) -> Dict:
    """Analyze spatial relationships in detail."""
    
    if len(detections) < 2:
        return {"message": "Need at least 2 objects for relationship analysis"}
    
    # Import here to avoid circular imports
    from relationships.spatial_analyzer import SpatialAnalyzer
    from relationships.models import convert_detections_to_enhanced
    
    # Create spatial analyzer with default settings
    spatial_analyzer = SpatialAnalyzer()
    
    # Convert to enhanced format
    enhanced_detections = convert_detections_to_enhanced(detections)
    
    # Analyze relationships
    relationship_scores = spatial_analyzer.analyze_relationships(enhanced_detections)
    
    # Generate detailed analysis
    analysis = {
        "total_objects": len(enhanced_detections),
        "potential_relationships": len(relationship_scores),
        "spatial_metrics": {},
        "relationship_details": []
    }
    
    # Calculate detailed spatial metrics for each pair
    for (parent_id, child_id), score in relationship_scores.items():
        parent_obj = next((obj for obj in enhanced_detections if obj.id == parent_id), None)
        child_obj = next((obj for obj in enhanced_detections if obj.id == child_id), None)
        
        if parent_obj and child_obj:
            # Calculate individual metrics
            containment = spatial_analyzer.calculate_containment(child_obj.bbox, parent_obj.bbox)
            size_ratio = spatial_analyzer.calculate_size_ratio(child_obj.bbox, parent_obj.bbox)
            proximity = spatial_analyzer.calculate_proximity(child_obj.bbox, parent_obj.bbox)
            alignment = spatial_analyzer.calculate_alignment(child_obj.bbox, parent_obj.bbox)
            
            relationship_detail = {
                "parent": {
                    "id": parent_id,
                    "class": parent_obj.class_name,
                    "bbox": parent_obj.bbox
                },
                "child": {
                    "id": child_id,
                    "class": child_obj.class_name,
                    "bbox": child_obj.bbox
                },
                "spatial_scores": {
                    "overall": score,
                    "containment": containment,
                    "size_ratio": size_ratio,
                    "proximity": proximity,
                    "alignment": alignment
                }
            }
            
            analysis["relationship_details"].append(relationship_detail)
    
    # Sort by overall score
    analysis["relationship_details"].sort(key=lambda x: x["spatial_scores"]["overall"], reverse=True)
    
    return analysis


def main():
    parser = argparse.ArgumentParser(description='Advanced Spatial Recognition Demo')
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--output-dir', help='Output directory for results')
    parser.add_argument('--preset', default='general_purpose', 
                       choices=['general_purpose', 'kitchen_inventory', 'office_furniture', 
                               'strict_containment', 'loose_detection'],
                       help='Configuration preset')
    parser.add_argument('--model-size', default='s', choices=['s', 'm', 'l'], help='Model size')
    parser.add_argument('--confidence', type=float, default=0.3, help='Detection confidence threshold')
    parser.add_argument('--save-analysis', action='store_true', help='Save detailed analysis to JSON')
    parser.add_argument('--compare-presets', action='store_true', help='Compare multiple presets')
    
    args = parser.parse_args()
    
    # Validate input image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Image file not found: {image_path}")
        return 1
    
    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = image_path.parent / f"{image_path.stem}_analysis"
    
    output_dir.mkdir(exist_ok=True)
    
    try:
        if args.compare_presets:
            # Compare multiple presets
            presets = ['general_purpose', 'kitchen_inventory', 'office_furniture', 'strict_containment', 'loose_detection']
            comparison_results = {}
            
            logger.info("Comparing multiple configuration presets...")
            
            for preset in presets:
                logger.info(f"Testing preset: {preset}")
                
                # Create configuration
                config = create_custom_config(preset)
                
                # Initialize detector
                detector = YOLOEDetector(
                    model_size=args.model_size,
                    confidence_threshold=args.confidence,
                    enable_relationships=True,
                    relationship_config=config
                )
                
                # Run detection
                results = detector.detect_image(str(image_path))
                
                # Store results
                comparison_results[preset] = {
                    'total_detections': len(results['detections']),
                    'relationships': results.get('relationships', {}),
                    'config': config['relationships']
                }
                
                # Create visualization
                visualizer = Visualizer(show_relationships=True)
                vis = visualizer.visualize_detections(
                    image_path, results, show_relationships=True
                )
                
                vis_path = output_dir / f"{preset}_visualization.png"
                visualizer.image_processor.save_image(vis, str(vis_path))
                logger.info(f"Visualization saved: {vis_path}")
            
            # Save comparison results
            comparison_path = output_dir / "preset_comparison.json"
            with open(comparison_path, 'w') as f:
                json.dump(comparison_results, f, indent=2, default=str)
            
            logger.info(f"Comparison results saved: {comparison_path}")
            
            # Print summary
            logger.info("\nPreset Comparison Summary:")
            logger.info("-" * 60)
            for preset, data in comparison_results.items():
                rel_data = data['relationships']
                logger.info(f"{preset:20} | Objects: {data['total_detections']:2} | "
                          f"Relationships: {rel_data.get('total_relationships', 0):2} | "
                          f"Parents: {rel_data.get('objects_with_children', 0):2} | "
                          f"Children: {rel_data.get('objects_with_parents', 0):2}")
            
        else:
            # Single preset analysis
            logger.info(f"Running analysis with preset: {args.preset}")
            
            # Create configuration
            config = create_custom_config(args.preset)
            
            # Initialize detector
            detector = YOLOEDetector(
                model_size=args.model_size,
                confidence_threshold=args.confidence,
                enable_relationships=True,
                relationship_config=config
            )
            
            # Run detection
            results = detector.detect_image(str(image_path))
            detections = results['detections']
            
            logger.info(f"Found {len(detections)} objects")
            
            # Perform detailed spatial analysis
            logger.info("Performing detailed spatial analysis...")
            spatial_analysis = analyze_spatial_relationships(detections)
            
            # Create visualizations
            visualizer = Visualizer(show_relationships=True, relationship_line_thickness=3)
            
            # Main visualization
            main_vis = visualizer.visualize_detections(
                image_path, results, show_relationships=True,
                include_legend=True, include_info_panel=True
            )
            
            main_vis_path = output_dir / f"{args.preset}_main_visualization.png"
            visualizer.image_processor.save_image(main_vis, str(main_vis_path))
            
            # Summary visualization
            summary_vis = visualizer.create_detection_summary(results)
            summary_path = output_dir / f"{args.preset}_summary.png"
            visualizer.image_processor.save_image(summary_vis, str(summary_path))
            
            logger.info(f"Visualizations saved to: {output_dir}")
            
            # Print detailed analysis
            logger.info("\nSpatial Analysis Results:")
            logger.info("-" * 50)
            logger.info(f"Total objects: {spatial_analysis['total_objects']}")
            logger.info(f"Potential relationships: {spatial_analysis['potential_relationships']}")
            
            if spatial_analysis.get('relationship_details'):
                logger.info("\nTop Relationship Candidates:")
                for i, rel in enumerate(spatial_analysis['relationship_details'][:5]):
                    parent = rel['parent']
                    child = rel['child']
                    scores = rel['spatial_scores']
                    
                    logger.info(f"\n{i+1}. {parent['class']} → {child['class']}")
                    logger.info(f"   Overall Score: {scores['overall']:.3f}")
                    logger.info(f"   Containment:   {scores['containment']:.3f}")
                    logger.info(f"   Size Ratio:    {scores['size_ratio']:.3f}")
                    logger.info(f"   Proximity:     {scores['proximity']:.3f}")
                    logger.info(f"   Alignment:     {scores['alignment']:.3f}")
            
            # Save detailed analysis if requested
            if args.save_analysis:
                analysis_path = output_dir / f"{args.preset}_detailed_analysis.json"
                
                full_analysis = {
                    'image_path': str(image_path),
                    'preset': args.preset,
                    'configuration': config,
                    'detection_results': results,
                    'spatial_analysis': spatial_analysis
                }
                
                with open(analysis_path, 'w') as f:
                    json.dump(full_analysis, f, indent=2, default=str)
                
                logger.info(f"Detailed analysis saved: {analysis_path}")
        
        logger.info("Analysis completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())