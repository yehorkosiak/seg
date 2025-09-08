#!/usr/bin/env python3
"""
YOLOE Detection and Visualization Demo

This script demonstrates the basic usage of the YOLOE detector and visualizer
for object detection and segmentation with comprehensive visualization.

Usage:
    python detect_and_visualize.py --image path/to/image.jpg --prompt "person, car, dog"
    python detect_and_visualize.py --image path/to/image.jpg  # Prompt-free detection
"""

import sys
import argparse
from pathlib import Path
import logging

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src import YOLOEDetector, Visualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="YOLOE Detection and Visualization Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Text prompt detection
    python detect_and_visualize.py --image image.jpg --prompt "person, car, dog"
    
    # Prompt-free detection (built-in vocabulary)
    python detect_and_visualize.py --image image.jpg
    
    # Specify model size and confidence
    python detect_and_visualize.py --image image.jpg --model-size m --confidence 0.5
    
    # Save only the detection results without visualization
    python detect_and_visualize.py --image image.jpg --no-visualization --output results.json
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--image', '-i',
        type=str,
        required=True,
        help='Path to input image'
    )
    
    # Optional arguments
    parser.add_argument(
        '--prompt', '-p',
        type=str,
        default=None,
        help='Text prompt for detection (e.g., "person, car, dog"). If not provided, uses prompt-free detection.'
    )
    
    parser.add_argument(
        '--model-size',
        choices=['s', 'm', 'l'],
        default='s',
        help='Model size (s=small, m=medium, l=large). Default: s'
    )
    
    parser.add_argument(
        '--model-version',
        choices=['v8', '11'],
        default='v8',
        help='Model version. Default: v8'
    )
    
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.3,
        help='Confidence threshold for detections (0.0-1.0). Default: 0.3'
    )
    
    parser.add_argument(
        '--iou-threshold',
        type=float,
        default=0.5,
        help='IoU threshold for NMS (0.0-1.0). Default: 0.5'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output path for visualization. If not provided, saves as {input_name}_detected.jpg'
    )
    
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='Skip visualization and only save detection results as JSON'
    )
    
    parser.add_argument(
        '--no-masks',
        action='store_true',
        help='Disable segmentation masks in visualization'
    )
    
    parser.add_argument(
        '--no-boxes',
        action='store_true',
        help='Disable bounding boxes in visualization'
    )
    
    parser.add_argument(
        '--no-legend',
        action='store_true',
        help='Disable legend in visualization'
    )
    
    parser.add_argument(
        '--include-histogram',
        action='store_true',
        help='Include confidence histogram in visualization'
    )
    
    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda', 'mps'],
        default=None,
        help='Device to use for inference. If not specified, auto-detects best available device.'
    )
    
    args = parser.parse_args()
    
    # Validate input image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error(f"Input image not found: {image_path}")
        sys.exit(1)
    
    # Create output path if not specified
    if args.output is None:
        # Use output directory in repository
        output_dir = Path(__file__).parent.parent / "output"
        output_dir.mkdir(exist_ok=True)
        
        if args.no_visualization:
            args.output = output_dir / f"{image_path.stem}_detections.json"
        else:
            args.output = output_dir / f"{image_path.stem}_detected.jpg"
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Initialize detector
        logger.info(f"Initializing YOLOE detector...")
        logger.info(f"Model: yoloe-{args.model_version}-{args.model_size}")
        logger.info(f"Device: {args.device or 'auto-detect'}")
        logger.info(f"Confidence threshold: {args.confidence}")
        
        detector = YOLOEDetector(
            model_size=args.model_size,
            model_version=args.model_version,
            device=args.device,
            confidence_threshold=args.confidence,
            iou_threshold=args.iou_threshold
        )
        
        # Run detection
        logger.info(f"Processing image: {image_path}")
        if args.prompt:
            logger.info(f"Using text prompt: '{args.prompt}'")
            prompt_type = 'text'
        else:
            logger.info("Using prompt-free detection")
            prompt_type = 'free'
        
        detection_results = detector.detect_image(
            image_path,
            prompt=args.prompt,
            prompt_type=prompt_type,
            return_masks=not args.no_masks
        )
        
        # Print detection summary
        detections = detection_results['detections']
        logger.info(f"Found {len(detections)} detections")
        
        if detections:
            # Group by class
            class_counts = {}
            for det in detections:
                class_name = det['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            logger.info("Detected classes:")
            for class_name, count in sorted(class_counts.items()):
                avg_conf = np.mean([det['confidence'] for det in detections 
                                  if det['class_name'] == class_name])
                logger.info(f"  {class_name}: {count} instances (avg confidence: {avg_conf:.2f})")
        
        # Handle output
        if args.no_visualization:
            # Save detection results as JSON
            import json
            with open(output_path, 'w') as f:
                json.dump(detection_results, f, indent=2, default=str)
            logger.info(f"Detection results saved to: {output_path}")
        
        else:
            # Create visualization
            logger.info("Creating visualization...")
            
            visualizer = Visualizer(
                show_masks=not args.no_masks,
                show_boxes=not args.no_boxes
            )
            
            visualization = visualizer.visualize_detections(
                image_path,
                detection_results,
                output_path=output_path,
                include_legend=not args.no_legend,
                include_info_panel=True,
                include_histogram=args.include_histogram
            )
            
            logger.info(f"Visualization saved to: {output_path}")
            
            # Also create a summary  
            summary_path = output_path.parent / f"{output_path.stem}_summary.jpg"
            summary = visualizer.create_detection_summary(detection_results)
            
            import cv2
            cv2.imwrite(str(summary_path), summary)
            logger.info(f"Detection summary saved to: {summary_path}")
        
        # Print model info
        model_info = detector.get_model_info()
        logger.info("Model Information:")
        for key, value in model_info.items():
            logger.info(f"  {key}: {value}")
        
        logger.info("Processing completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Error during processing: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    # Import numpy for statistics
    import numpy as np
    main()