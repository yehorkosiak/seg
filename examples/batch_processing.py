#!/usr/bin/env python3
"""
YOLOE Batch Processing Demo

This script demonstrates batch processing of multiple images using YOLOE
with comprehensive visualization and reporting capabilities.

Usage:
    python batch_processing.py --input-dir images/ --output-dir results/
    python batch_processing.py --input-dir images/ --prompt "person, car" --create-grid
"""

import sys
import argparse
from pathlib import Path
import logging
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src import YOLOEDetector, Visualizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BatchProcessor:
    """Batch processing manager for YOLOE detection."""
    
    def __init__(self, detector: YOLOEDetector, visualizer: Visualizer):
        self.detector = detector
        self.visualizer = visualizer
        
    def process_single_image(
        self,
        image_path: Path,
        output_dir: Path,
        prompt: str = None,
        create_visualization: bool = True
    ) -> dict:
        """
        Process a single image and return results.
        
        Args:
            image_path: Path to input image
            output_dir: Output directory
            prompt: Text prompt for detection
            create_visualization: Whether to create visualization
            
        Returns:
            Processing results dictionary
        """
        start_time = time.time()
        
        try:
            # Run detection
            detection_results = self.detector.detect_image(
                image_path,
                prompt=prompt,
                prompt_type='text' if prompt else 'free'
            )
            
            detections = detection_results['detections']
            processing_time = time.time() - start_time
            
            # Create output paths
            base_name = image_path.stem
            json_path = output_dir / f"{base_name}_detections.json"
            
            # Save detection results
            with open(json_path, 'w') as f:
                json.dump(detection_results, f, indent=2, default=str)
            
            result = {
                'image_path': str(image_path),
                'output_json': str(json_path),
                'detection_count': len(detections),
                'processing_time': processing_time,
                'success': True,
                'error': None
            }
            
            # Create visualization if requested
            if create_visualization:
                viz_path = output_dir / f"{base_name}_visualization.jpg"
                
                try:
                    self.visualizer.visualize_detections(
                        image_path,
                        detection_results,
                        output_path=viz_path,
                        include_legend=True,
                        include_info_panel=True
                    )
                    result['output_visualization'] = str(viz_path)
                    
                    # Also create summary
                    summary_path = output_dir / f"{base_name}_summary.jpg"
                    summary = self.visualizer.create_detection_summary(detection_results)
                    cv2.imwrite(str(summary_path), summary)
                    result['output_summary'] = str(summary_path)
                    
                except Exception as e:
                    logger.warning(f"Failed to create visualization for {image_path}: {e}")
                    result['visualization_error'] = str(e)
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to process {image_path}: {e}")
            return {
                'image_path': str(image_path),
                'detection_count': 0,
                'processing_time': time.time() - start_time,
                'success': False,
                'error': str(e)
            }
    
    def process_batch(
        self,
        image_paths: list,
        output_dir: Path,
        prompt: str = None,
        create_visualization: bool = True,
        max_workers: int = 1
    ) -> dict:
        """
        Process batch of images with optional parallel processing.
        
        Args:
            image_paths: List of image paths
            output_dir: Output directory
            prompt: Text prompt for detection
            create_visualization: Whether to create visualizations
            max_workers: Number of worker threads (1 = sequential)
            
        Returns:
            Batch processing results
        """
        results = {
            'total_images': len(image_paths),
            'successful': 0,
            'failed': 0,
            'total_detections': 0,
            'total_processing_time': 0.0,
            'results': [],
            'class_distribution': {},
            'confidence_stats': {'min': 1.0, 'max': 0.0, 'avg': 0.0}
        }
        
        start_time = time.time()
        
        if max_workers > 1:
            # Parallel processing
            logger.info(f"Processing {len(image_paths)} images with {max_workers} workers...")
            
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_path = {
                    executor.submit(
                        self.process_single_image,
                        image_path, output_dir, prompt, create_visualization
                    ): image_path
                    for image_path in image_paths
                }
                
                for future in as_completed(future_to_path):
                    result = future.result()
                    results['results'].append(result)
                    
                    if result['success']:
                        results['successful'] += 1
                        results['total_detections'] += result['detection_count']
                    else:
                        results['failed'] += 1
                    
                    results['total_processing_time'] += result['processing_time']
        else:
            # Sequential processing
            logger.info(f"Processing {len(image_paths)} images sequentially...")
            
            for i, image_path in enumerate(image_paths):
                logger.info(f"Processing {i+1}/{len(image_paths)}: {image_path.name}")
                
                result = self.process_single_image(
                    image_path, output_dir, prompt, create_visualization
                )
                results['results'].append(result)
                
                if result['success']:
                    results['successful'] += 1
                    results['total_detections'] += result['detection_count']
                else:
                    results['failed'] += 1
                
                results['total_processing_time'] += result['processing_time']
        
        results['batch_processing_time'] = time.time() - start_time
        
        # Calculate additional statistics
        self._calculate_statistics(results, output_dir)
        
        return results
    
    def _calculate_statistics(self, results: dict, output_dir: Path):
        """Calculate additional statistics from batch results."""
        all_confidences = []
        
        # Load all detection results to calculate statistics
        for result in results['results']:
            if result['success'] and 'output_json' in result:
                try:
                    with open(result['output_json'], 'r') as f:
                        detection_data = json.load(f)
                    
                    for detection in detection_data['detections']:
                        class_name = detection['class_name']
                        confidence = detection['confidence']
                        
                        # Update class distribution
                        results['class_distribution'][class_name] = (
                            results['class_distribution'].get(class_name, 0) + 1
                        )
                        
                        all_confidences.append(confidence)
                        
                except Exception as e:
                    logger.warning(f"Failed to read detection results: {e}")
        
        # Calculate confidence statistics
        if all_confidences:
            results['confidence_stats'] = {
                'min': min(all_confidences),
                'max': max(all_confidences),
                'avg': np.mean(all_confidences),
                'std': np.std(all_confidences)
            }
        
        # Save batch summary
        summary_path = output_dir / 'batch_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Batch summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="YOLOE Batch Processing Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic batch processing
    python batch_processing.py --input-dir images/ --output-dir results/
    
    # With text prompt and grid creation
    python batch_processing.py --input-dir images/ --prompt "person, car" --create-grid
    
    # Parallel processing with custom settings
    python batch_processing.py --input-dir images/ --workers 4 --model-size m
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--input-dir', '-i',
        type=str,
        required=True,
        help='Directory containing input images'
    )
    
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        required=True,
        help='Directory to save results'
    )
    
    # Optional arguments
    parser.add_argument(
        '--prompt', '-p',
        type=str,
        default=None,
        help='Text prompt for detection'
    )
    
    parser.add_argument(
        '--model-size',
        choices=['s', 'm', 'l'],
        default='s',
        help='Model size. Default: s'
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
        help='Confidence threshold. Default: 0.3'
    )
    
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='Number of parallel workers (1 = sequential). Default: 1'
    )
    
    parser.add_argument(
        '--extensions',
        nargs='+',
        default=['.jpg', '.jpeg', '.png', '.bmp', '.tiff'],
        help='Valid image extensions. Default: .jpg .jpeg .png .bmp .tiff'
    )
    
    parser.add_argument(
        '--no-visualization',
        action='store_true',
        help='Skip individual visualizations'
    )
    
    parser.add_argument(
        '--create-grid',
        action='store_true',
        help='Create comparison grid of all results'
    )
    
    parser.add_argument(
        '--grid-cols',
        type=int,
        default=3,
        help='Number of columns in comparison grid. Default: 3'
    )
    
    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda', 'mps'],
        default=None,
        help='Device to use for inference'
    )
    
    args = parser.parse_args()
    
    # Validate directories
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Use output directory relative to repository if not absolute path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        repo_root = Path(__file__).parent.parent
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find input images
    image_paths = []
    for ext in args.extensions:
        image_paths.extend(input_dir.glob(f'*{ext}'))
        image_paths.extend(input_dir.glob(f'*{ext.upper()}'))
    
    if not image_paths:
        logger.error(f"No images found in {input_dir} with extensions {args.extensions}")
        sys.exit(1)
    
    logger.info(f"Found {len(image_paths)} images to process")
    
    try:
        # Initialize detector and visualizer
        logger.info("Initializing YOLOE detector...")
        detector = YOLOEDetector(
            model_size=args.model_size,
            model_version=args.model_version,
            device=args.device,
            confidence_threshold=args.confidence
        )
        
        visualizer = Visualizer()
        processor = BatchProcessor(detector, visualizer)
        
        # Process batch
        results = processor.process_batch(
            image_paths,
            output_dir,
            prompt=args.prompt,
            create_visualization=not args.no_visualization,
            max_workers=args.workers
        )
        
        # Print summary
        logger.info("="*50)
        logger.info("BATCH PROCESSING SUMMARY")
        logger.info("="*50)
        logger.info(f"Total images: {results['total_images']}")
        logger.info(f"Successful: {results['successful']}")
        logger.info(f"Failed: {results['failed']}")
        logger.info(f"Total detections: {results['total_detections']}")
        logger.info(f"Processing time: {results['total_processing_time']:.2f}s")
        logger.info(f"Batch time: {results['batch_processing_time']:.2f}s")
        logger.info(f"Avg per image: {results['total_processing_time']/len(image_paths):.2f}s")
        
        if results['class_distribution']:
            logger.info("\nClass Distribution:")
            for class_name, count in sorted(results['class_distribution'].items(), 
                                          key=lambda x: x[1], reverse=True):
                logger.info(f"  {class_name}: {count}")
        
        conf_stats = results['confidence_stats']
        if conf_stats['avg'] > 0:
            logger.info(f"\nConfidence Statistics:")
            logger.info(f"  Average: {conf_stats['avg']:.3f}")
            logger.info(f"  Min: {conf_stats['min']:.3f}")
            logger.info(f"  Max: {conf_stats['max']:.3f}")
            logger.info(f"  Std: {conf_stats['std']:.3f}")
        
        # Create comparison grid if requested
        if args.create_grid and results['successful'] > 0:
            logger.info("Creating comparison grid...")
            
            # Load successful results for grid
            successful_results = [(result['image_path'], 
                                 json.load(open(result['output_json'])))
                                for result in results['results']
                                if result['success'] and 'output_json' in result]
            
            if successful_results:
                grid_image = visualizer.create_comparison_grid(
                    successful_results[:min(12, len(successful_results))],  # Max 12 images
                    grid_cols=args.grid_cols
                )
                
                grid_path = output_dir / 'comparison_grid.jpg'
                cv2.imwrite(str(grid_path), grid_image)
                logger.info(f"Comparison grid saved to: {grid_path}")
        
        logger.info(f"\nAll results saved to: {output_dir}")
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        logger.error(f"Error during batch processing: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        sys.exit(1)


if __name__ == '__main__':
    main()