#!/usr/bin/env python3
"""
Enhanced YOLOE Detection with Category Classification Demo

This script demonstrates the integration of YOLOE object detection with
the new category classification system, showing how detected objects are
automatically categorized and classified as Personal or Structural items.
"""

import sys
import argparse
from pathlib import Path
import json
import logging

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.enhanced_detector import EnhancedYOLOEDetector, create_enhanced_detector
from src import Visualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_detection_summary(results):
    """Print a formatted summary of detection results with classification."""
    print("\n" + "=" * 70)
    print(" DETECTION RESULTS WITH CLASSIFICATION")
    print("=" * 70)
    
    detections = results.get('detections', [])
    if not detections:
        print("No objects detected.")
        return
    
    print(f"Found {len(detections)} objects:")
    print()
    
    # Group by category for better organization
    categories = {}
    for detection in detections:
        category = detection.get('category', 'Unknown')
        if category not in categories:
            categories[category] = []
        categories[category].append(detection)
    
    for category, items in sorted(categories.items()):
        print(f"🏷️  {category} ({len(items)} items):")
        
        for detection in items:
            name = detection['class_name']
            confidence = detection['confidence']
            classification = detection.get('classification', 'Unknown')
            class_confidence = detection.get('classification_confidence', 0.0)
            method = detection.get('classification_method', 'unknown')
            
            # Icons for classification
            class_icon = "👤" if classification == "Personal" else "🏠" if classification == "Structural" else "❓"
            
            # Confidence bars
            detect_bar = "█" * int(confidence * 10)
            class_bar = "█" * int(class_confidence * 10)
            
            print(f"  {class_icon} {name:<20}")
            print(f"     Detection:  {detect_bar:<10} {confidence:.1%}")
            print(f"     Category:   {class_bar:<10} {class_confidence:.1%} ({method})")
            print(f"     Type:       {classification}")
            
            # Show reasoning if available
            metadata = detection.get('classification_metadata', {})
            if metadata.get('reasoning'):
                print(f"     Reasoning:  {metadata['reasoning']}")
            
            print()
    
    # Show classification summary
    if 'classification_summary' in results:
        summary = results['classification_summary']
        print("📊 Classification Summary:")
        print(f"   Total Objects: {summary['total_objects']}")
        print(f"   Average Confidence: {summary['average_confidence']:.1%}")
        print(f"   High Confidence: {summary['high_confidence_count']}")
        print(f"   Methods Used: {', '.join(summary['methods'].keys())}")
        print()


def run_single_image_demo(image_path, args):
    """Run detection and classification on a single image."""
    print(f"\n🖼️  Processing: {image_path}")
    
    # Create enhanced detector
    detector = create_enhanced_detector(
        model_size=args.model_size,
        enable_classification=not args.no_classification,
        enable_llm_fallback=not args.no_llm,
        cache_classifications=not args.no_cache,
        openai_api_key=args.openai_api_key
    )
    
    # Prepare image context if provided
    image_context = {}
    if args.room_type:
        image_context['room'] = args.room_type
    if args.location:
        image_context['location'] = args.location
    
    try:
        # Run detection with classification
        results = detector.detect_image(
            image=image_path,
            prompt=args.prompt,
            prompt_type='text' if args.prompt else 'free',
            return_masks=not args.no_masks,
            image_context=image_context if image_context else None
        )
        
        # Print results
        print_detection_summary(results)
        
        # Create visualization if requested
        if not args.no_visualization:
            visualizer = Visualizer(
                show_confidence=True,
                show_masks=not args.no_masks,
                show_boxes=True
            )
            
            # Determine output path
            input_path = Path(image_path)
            output_path = args.output or f"{input_path.stem}_enhanced{input_path.suffix}"
            
            # Create enhanced visualization
            output_image = visualizer.visualize_detections(
                image=image_path,
                detection_results=results,
                output_path=output_path,
                include_legend=True,
                include_info_panel=True
            )
            
            print(f"💾 Enhanced visualization saved to: {output_path}")
        
        # Save JSON results if requested
        if args.save_json:
            json_path = args.save_json
            if json_path == True:  # Default name
                json_path = f"{Path(image_path).stem}_results.json"
            
            # Convert numpy arrays to lists for JSON serialization
            json_results = json.loads(json.dumps(results, default=str))
            
            with open(json_path, 'w') as f:
                json.dump(json_results, f, indent=2)
            
            print(f"💾 Results saved to: {json_path}")
        
        # Show performance statistics
        if hasattr(detector, 'get_classification_statistics'):
            stats = detector.get_classification_statistics()
            if 'error' not in stats and stats.get('total_classifications', 0) > 0:
                print("\n📊 Classification Performance:")
                print(f"   Success Rate: {stats.get('success_rate', 0):.1f}%")
                print(f"   Pattern Match Rate: {stats.get('pattern_match_rate', 0):.1f}%")
                if 'cache' in stats:
                    print(f"   Cache Hit Rate: {stats['cache']['hit_rate_percent']:.1f}%")
        
        return results
        
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        raise


def run_classification_only_demo(objects, args):
    """Run classification only on a list of object names."""
    print(f"\n🏷️  Classifying objects: {', '.join(objects)}")
    
    # Create enhanced detector  
    detector = create_enhanced_detector(
        enable_classification=True,
        enable_llm_fallback=not args.no_llm,
        cache_classifications=not args.no_cache,
        openai_api_key=args.openai_api_key
    )
    
    if not hasattr(detector, 'classify_objects'):
        print("❌ Classification not available")
        return
    
    try:
        # Classify objects
        results = detector.classify_objects(objects)
        
        print("\n📋 Classification Results:")
        print()
        
        for result in results:
            name = result['object_name']
            category = result['category']
            classification = result['classification']
            confidence = result['confidence']
            method = result['method']
            
            class_icon = "👤" if classification == "Personal" else "🏠" if classification == "Structural" else "❓"
            confidence_bar = "█" * int(confidence * 10)
            
            print(f"{class_icon} {name:<20} → {category:<15} | {classification}")
            print(f"   Confidence: {confidence_bar:<10} {confidence:.1%} ({method})")
            if result.get('reasoning'):
                print(f"   Reasoning:  {result['reasoning']}")
            print()
        
        return results
        
    except Exception as e:
        logger.error(f"Classification failed: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Enhanced YOLOE Detection with Category Classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic detection with classification
    python enhanced_detection_demo.py --image image.jpg
    
    # Detection with room context
    python enhanced_detection_demo.py --image kitchen.jpg --room-type kitchen
    
    # Text prompt detection
    python enhanced_detection_demo.py --image image.jpg --prompt "furniture, electronics"
    
    # Classification only mode
    python enhanced_detection_demo.py --classify "TV, sofa, microwave, painting"
    
    # Disable LLM fallback (pattern matching only)
    python enhanced_detection_demo.py --image image.jpg --no-llm
    
    # Save detailed results
    python enhanced_detection_demo.py --image image.jpg --save-json results.json
        """
    )
    
    # Input options
    parser.add_argument('--image', type=str, help='Input image path')
    parser.add_argument('--classify', type=str, 
                       help='Comma-separated list of objects to classify (no detection)')
    
    # Detection options
    parser.add_argument('--prompt', type=str, help='Text prompt for detection')
    parser.add_argument('--model-size', choices=['s', 'm', 'l'], default='s',
                       help='YOLOE model size')
    parser.add_argument('--no-masks', action='store_true',
                       help='Disable segmentation masks')
    
    # Classification options
    parser.add_argument('--no-classification', action='store_true',
                       help='Disable category classification')
    parser.add_argument('--no-llm', action='store_true',
                       help='Disable LLM fallback (pattern matching only)')
    parser.add_argument('--no-cache', action='store_true',
                       help='Disable classification caching')
    parser.add_argument('--openai-api-key', type=str,
                       help='OpenAI API key (overrides OPENAI_API_KEY env var)')
    
    # Context options
    parser.add_argument('--room-type', type=str,
                       help='Room type context (kitchen, bedroom, office, etc.)')
    parser.add_argument('--location', type=str,
                       help='Location context within room')
    
    # Output options
    parser.add_argument('--output', type=str, help='Output image path')
    parser.add_argument('--no-visualization', action='store_true',
                       help='Skip creating visualization')
    parser.add_argument('--save-json', nargs='?', const=True,
                       help='Save results as JSON (optional: specify filename)')
    
    # Parse arguments
    args = parser.parse_args()
    
    # Validate arguments
    if not args.image and not args.classify:
        parser.error("Must specify either --image or --classify")
    
    if args.image and args.classify:
        parser.error("Cannot specify both --image and --classify")
    
    if args.classify and (args.no_classification or args.prompt or args.no_masks):
        parser.error("Classification-only mode doesn't support detection options")
    
    try:
        print("🏠 Enhanced YOLOE Detection with Category Classification")
        print("=" * 60)
        
        if args.image:
            # Check if image exists
            if not Path(args.image).exists():
                print(f"❌ Image file not found: {args.image}")
                return 1
            
            results = run_single_image_demo(args.image, args)
            
        elif args.classify:
            # Parse object list
            objects = [obj.strip() for obj in args.classify.split(',')]
            results = run_classification_only_demo(objects, args)
        
        print("\n✅ Demo completed successfully!")
        return 0
        
    except KeyboardInterrupt:
        print("\n⏹️  Demo interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        logger.exception("Full error details:")
        return 1


if __name__ == "__main__":
    exit(main())