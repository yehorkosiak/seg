#!/usr/bin/env python3
"""
Enhanced Contextual Detection Demo

Demonstrates the enhanced contextual awareness system that provides better object 
labeling by analyzing each object within its spatial and environmental context.

This system creates focused crops of each detected object with surrounding context,
then uses ChatGPT to analyze each object individually with full spatial awareness
for more accurate and contextually-informed labeling.

Usage Examples:
    # Basic enhanced detection
    python enhanced_contextual_detection.py --image sample_images/kitchen.jpg --api-key YOUR_KEY
    
    # With custom batch size and confidence thresholds
    python enhanced_contextual_detection.py --image office.jpg --api-key YOUR_KEY --batch-size 3 --min-confidence 0.2
    
    # Disable spatial analysis (scene analysis only)
    python enhanced_contextual_detection.py --image room.jpg --api-key YOUR_KEY --disable-spatial
    
    # Full verbose mode with detailed logging
    python enhanced_contextual_detection.py --image complex_scene.jpg --api-key YOUR_KEY --verbose
"""

import argparse
import sys
import os
from pathlib import Path
import json
import time
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.yoloe_detector import YOLOEDetector
    from src.visualizer import Visualizer
    from src.vision.enhanced_pipeline import EnhancedVisionPipeline, EnhancedPipelineConfig
    from openai import OpenAI
except ImportError as e:
    print(f"Import error: {e}")
    print("Please ensure you're running from the SegmentationPH root directory")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('enhanced_detection.log', mode='a')
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class DemoConfig:
    """Configuration for enhanced detection demo"""
    # API Configuration
    api_key: str
    model: str = "gpt-4o-mini"
    
    # YOLOE Configuration
    yoloe_model_size: str = 's'
    yoloe_confidence: float = 0.3
    yoloe_iou: float = 0.5
    
    # Pipeline Configuration
    enable_spatial_analysis: bool = True
    enable_scene_analysis: bool = True
    batch_size: int = 5
    min_confidence_threshold: float = 0.15
    max_objects: int = 25
    
    # Output Configuration
    save_visualizations: bool = True
    save_detailed_json: bool = True
    create_comparison: bool = True


class EnhancedDetectionDemo:
    """
    Demonstration class for Enhanced Contextual Object Analysis System
    
    This demo showcases the improvement in object labeling accuracy achieved
    through spatial context analysis and environmental understanding.
    """
    
    def __init__(self, config: DemoConfig, output_dir: str = "output"):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize components
        self._initialize_detector()
        self._initialize_vision_client()
        self._initialize_pipeline()
        self._initialize_visualizer()
        
        logger.info("🚀 Enhanced Detection Demo initialized")
    
    def _initialize_detector(self):
        """Initialize YOLOE detector"""
        logger.info("🔍 Initializing YOLOE detector...")
        
        try:
            self.detector = YOLOEDetector(
                model_size=self.config.yoloe_model_size,
                confidence_threshold=self.config.yoloe_confidence,
                iou_threshold=self.config.yoloe_iou
            )
            logger.info(f"✅ YOLOE detector initialized (model: {self.config.yoloe_model_size})")
            
        except Exception as e:
            logger.error(f"Failed to initialize YOLOE detector: {e}")
            raise
    
    def _initialize_vision_client(self):
        """Initialize OpenAI Vision client"""
        logger.info("🧠 Initializing Vision API client...")
        
        if not self.config.api_key:
            raise ValueError("OpenAI API key required for enhanced analysis")
        
        try:
            self.vision_client = OpenAI(api_key=self.config.api_key)
            logger.info("✅ Vision API client initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize Vision client: {e}")
            raise
    
    def _initialize_pipeline(self):
        """Initialize enhanced vision pipeline"""
        logger.info("🎯 Initializing enhanced vision pipeline...")
        
        try:
            # Create pipeline configuration
            pipeline_config = EnhancedPipelineConfig(
                enable_scene_analysis=self.config.enable_scene_analysis,
                enable_spatial_analysis=self.config.enable_spatial_analysis,
                batch_size=self.config.batch_size,
                min_confidence_threshold=self.config.min_confidence_threshold
                # Removed max_objects_for_full_analysis - process all YOLOE detected objects
            )
            
            # Initialize pipeline
            self.pipeline = EnhancedVisionPipeline(
                config=self.config,
                vision_client=self.vision_client,
                pipeline_config=pipeline_config
            )
            
            logger.info("✅ Enhanced vision pipeline initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize enhanced pipeline: {e}")
            raise
    
    def _initialize_visualizer(self):
        """Initialize visualization system"""
        logger.info("🎨 Initializing visualizer...")
        
        try:
            self.visualizer = Visualizer(
                show_confidence=True,
                show_masks=True,
                show_boxes=True,
                mask_alpha=0.6
            )
            logger.info("✅ Visualizer initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize visualizer: {e}")
            raise
    
    def run_enhanced_detection(self, image_path: str) -> Dict[str, Any]:
        """
        Run complete enhanced contextual detection workflow
        
        Args:
            image_path: Path to input image
            
        Returns:
            Complete detection results with enhancement analysis
        """
        start_time = time.time()
        image_path = Path(image_path).resolve()
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        logger.info(f"🚀 Starting enhanced detection: {image_path.name}")
        
        try:
            # Step 1: Initial YOLOE Detection
            logger.info("🔍 Step 1: Running YOLOE detection...")
            yoloe_results = self.detector.detect_image(str(image_path), prompt_type='free')
            
            yoloe_objects = self._convert_to_objects(yoloe_results['detections'])
            logger.info(f"YOLOE detected {len(yoloe_objects)} objects")
            
            # Step 2: Enhanced Contextual Analysis
            logger.info("✨ Step 2: Running enhanced contextual analysis...")
            enhanced_results = self.pipeline.process_image_with_enhanced_context(
                str(image_path), yoloe_objects, yoloe_results.get('model_info', {})
            )
            
            # Step 3: Create Visualizations
            logger.info("🎨 Step 3: Creating visualizations...")
            if self.config.save_visualizations:
                visualization_paths = self._create_visualizations(
                    image_path, yoloe_results, enhanced_results
                )
            else:
                visualization_paths = {}
            
            # Step 4: Save Detailed Results
            logger.info("💾 Step 4: Saving detailed results...")
            if self.config.save_detailed_json:
                json_path = self._save_detailed_results(image_path, enhanced_results)
            else:
                json_path = None
            
            # Step 5: Generate Comprehensive Report
            logger.info("📊 Step 5: Generating comprehensive report...")
            total_time = time.time() - start_time
            
            report = self._generate_comprehensive_report(
                image_path, yoloe_results, enhanced_results, total_time
            )
            
            # Final results
            final_results = {
                'image_path': str(image_path),
                'processing_time': total_time,
                'yoloe_results': yoloe_results,
                'enhanced_results': enhanced_results,
                'visualization_paths': visualization_paths,
                'json_path': json_path,
                'comprehensive_report': report,
                'success': True
            }
            
            logger.info(f"🎉 Enhanced detection completed in {total_time:.2f}s")
            return final_results
            
        except Exception as e:
            logger.error(f"Enhanced detection failed: {e}")
            return {
                'image_path': str(image_path),
                'error': str(e),
                'success': False
            }
    
    def _convert_to_objects(self, detections: List[Dict]) -> List[Any]:
        """Convert YOLOE detections to object format for pipeline"""
        
        class DetectedObject:
            def __init__(self, detection_data, obj_id):
                self.id = obj_id
                self.bbox = detection_data['bbox']
                self.yoloe_class = detection_data['class_name']
                self.yoloe_confidence = detection_data['confidence']
                self.mask = detection_data.get('mask')
        
        return [DetectedObject(det, i) for i, det in enumerate(detections)]
    
    def _create_visualizations(
        self, 
        image_path: Path, 
        yoloe_results: Dict[str, Any],
        enhanced_results: Dict[str, Any]
    ) -> Dict[str, str]:
        """Create comprehensive visualizations"""
        
        image_name = image_path.stem
        visualization_paths = {}
        
        try:
            # Original YOLOE visualization
            yoloe_output = self.output_dir / f"{image_name}_yoloe_original.jpg"
            self.visualizer.visualize_detections(
                str(image_path),
                yoloe_results,
                output_path=str(yoloe_output),
                include_legend=True,
                include_info_panel=True
            )
            visualization_paths['yoloe_original'] = str(yoloe_output)
            logger.info(f"Created YOLOE visualization: {yoloe_output.name}")
            
            # Enhanced results visualization
            enhanced_output = self.output_dir / f"{image_name}_enhanced.jpg"
            self._create_enhanced_visualization(
                image_path, enhanced_results, enhanced_output
            )
            visualization_paths['enhanced'] = str(enhanced_output)
            logger.info(f"Created enhanced visualization: {enhanced_output.name}")
            
            # Comparison visualization (if enabled)
            if self.config.create_comparison:
                comparison_output = self.output_dir / f"{image_name}_comparison.jpg"
                self._create_comparison_visualization(
                    image_path, yoloe_results, enhanced_results, comparison_output
                )
                visualization_paths['comparison'] = str(comparison_output)
                logger.info(f"Created comparison visualization: {comparison_output.name}")
            
            return visualization_paths
            
        except Exception as e:
            logger.error(f"Visualization creation failed: {e}")
            return {}
    
    def _create_enhanced_visualization(
        self, 
        image_path: Path,
        enhanced_results: Dict[str, Any],
        output_path: Path
    ):
        """Create visualization for enhanced results"""
        
        final_results = enhanced_results.get('enhanced_results', {})
        objects = final_results.get('objects', [])
        
        if not objects:
            logger.warning("No enhanced objects to visualize")
            return
        
        # Convert enhanced objects back to detection format
        enhanced_detections = {
            'detections': [],
            'image_size': None,
            'model_info': final_results.get('model_info', {})
        }
        
        for obj in objects:
            detection = {
                'bbox': obj['bbox'],
                'confidence': obj['combined_confidence'],
                'class_name': obj['refined_label'],
                'class_id': obj['id'],
                'enhancement_info': {
                    'original_label': obj['original_label'],
                    'confidence_boost': obj['combined_confidence'] - obj['yoloe_confidence'],
                    'reasoning': obj['reasoning'][:100] + "..." if len(obj['reasoning']) > 100 else obj['reasoning']
                }
            }
            enhanced_detections['detections'].append(detection)
        
        # Create visualization
        self.visualizer.visualize_detections(
            str(image_path),
            enhanced_detections,
            output_path=str(output_path),
            include_legend=True,
            include_info_panel=True
        )
    
    def _create_comparison_visualization(
        self,
        image_path: Path,
        yoloe_results: Dict[str, Any],
        enhanced_results: Dict[str, Any],
        output_path: Path
    ):
        """Create side-by-side comparison visualization"""
        
        # For now, create enhanced visualization
        # TODO: Implement actual side-by-side comparison
        self._create_enhanced_visualization(image_path, enhanced_results, output_path)
    
    def _save_detailed_results(
        self, 
        image_path: Path,
        enhanced_results: Dict[str, Any]
    ) -> str:
        """Save detailed results to JSON"""
        
        image_name = image_path.stem
        json_path = self.output_dir / f"{image_name}_enhanced_results.json"
        
        try:
            # Create serializable results
            serializable_results = {
                'image_path': str(image_path),
                'timestamp': time.time(),
                'enhanced_results': enhanced_results,
                'configuration': {
                    'yoloe_model_size': self.config.yoloe_model_size,
                    'yoloe_confidence': self.config.yoloe_confidence,
                    'spatial_analysis_enabled': self.config.enable_spatial_analysis,
                    'scene_analysis_enabled': self.config.enable_scene_analysis,
                    'batch_size': self.config.batch_size,
                    'min_confidence_threshold': self.config.min_confidence_threshold
                }
            }
            
            with open(json_path, 'w') as f:
                json.dump(serializable_results, f, indent=2, default=str)
            
            logger.info(f"Detailed results saved: {json_path.name}")
            return str(json_path)
            
        except Exception as e:
            logger.error(f"Failed to save detailed results: {e}")
            return ""
    
    def _generate_comprehensive_report(
        self,
        image_path: Path,
        yoloe_results: Dict[str, Any],
        enhanced_results: Dict[str, Any],
        processing_time: float
    ) -> str:
        """Generate comprehensive human-readable report"""
        
        # Extract key information
        image_name = image_path.name
        original_count = enhanced_results.get('original_object_count', 0)
        processed_count = enhanced_results.get('processed_object_count', 0)
        
        enhancement_summary = enhanced_results.get('enhancement_summary', {})
        performance_metrics = enhanced_results.get('performance_metrics', {})
        scene_context = enhanced_results.get('scene_context', {})
        
        # Build report sections
        report_lines = [
            "=" * 80,
            "ENHANCED CONTEXTUAL DETECTION ANALYSIS REPORT",
            "=" * 80,
            f"Image: {image_name}",
            f"Processing Time: {processing_time:.2f} seconds",
            f"Objects Detected: {original_count} → {processed_count} processed",
            "",
            "SCENE ANALYSIS:",
            f"  Scene Type: {scene_context.get('scene_type', 'unknown').title()}",
            f"  Description: {scene_context.get('description', 'N/A')[:120]}...",
            f"  Activity: {scene_context.get('activity', 'unknown')}",
            "",
            "ENHANCEMENT RESULTS:",
        ]
        
        # Add performance metrics
        if performance_metrics:
            label_changes = performance_metrics.get('label_changes', 0)
            conf_improvements = performance_metrics.get('confidence_improvements', 0)
            improvement_rate = performance_metrics.get('label_change_rate', 0)
            
            report_lines.extend([
                f"  Label Changes: {label_changes}/{processed_count} objects ({improvement_rate:.1%})",
                f"  Confidence Improvements: {conf_improvements}/{processed_count} objects",
                f"  Average Confidence Delta: {performance_metrics.get('average_confidence_delta', 0):.3f}",
                f"  Significant Improvements: {performance_metrics.get('significant_improvements', 0)} objects",
                "",
            ])
        
        # Add object-level details
        final_results = enhanced_results.get('enhanced_results', {})
        objects = final_results.get('objects', [])
        
        if objects:
            report_lines.append("OBJECT-LEVEL ENHANCEMENTS:")
            
            for obj in objects[:10]:  # Show first 10 objects
                original_label = obj.get('original_label', 'unknown')
                refined_label = obj.get('refined_label', 'unknown')
                yoloe_conf = obj.get('yoloe_confidence', 0)
                combined_conf = obj.get('combined_confidence', 0)
                
                enhancement_indicator = "🔄" if refined_label != original_label else "✓"
                confidence_change = f"{yoloe_conf:.2f} → {combined_conf:.2f}"
                
                report_lines.append(
                    f"  {enhancement_indicator} Object #{obj.get('id', 'unknown')}: "
                    f"{original_label} → {refined_label} (conf: {confidence_change})"
                )
            
            if len(objects) > 10:
                report_lines.append(f"  ... and {len(objects) - 10} more objects")
            
            report_lines.append("")
        
        # Add insights
        insights = final_results.get('insights', [])
        if insights:
            report_lines.append("KEY INSIGHTS:")
            for insight in insights[:8]:  # Top 8 insights
                report_lines.append(f"  • {insight}")
            report_lines.append("")
        
        # Processing efficiency
        efficiency = enhancement_summary.get('processing_efficiency', {})
        if efficiency:
            objects_per_sec = efficiency.get('objects_per_second', 0)
            report_lines.extend([
                "PROCESSING EFFICIENCY:",
                f"  Objects per Second: {objects_per_sec:.1f}",
                f"  Processing Ratio: {efficiency.get('processing_ratio', 0):.1%}",
                "",
            ])
        
        # Final assessment
        overall_success = enhancement_summary.get('overall_success', False)
        success_indicator = "🎉 SUCCESS" if overall_success else "ℹ️  NO CHANGES"
        
        report_lines.extend([
            "OVERALL ASSESSMENT:",
            f"  {success_indicator}: Enhanced analysis {'provided meaningful improvements' if overall_success else 'confirmed original classifications'}",
            "",
            "=" * 80
        ])
        
        return "\\n".join(report_lines)
    
    def get_pipeline_statistics(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        return self.pipeline.get_pipeline_statistics()


def create_demo_config_from_args(args) -> DemoConfig:
    """Create demo configuration from command line arguments"""
    
    # Get API key
    api_key = args.api_key or os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OpenAI API key required. Use --api-key or set OPENAI_API_KEY environment variable.")
    
    return DemoConfig(
        api_key=api_key,
        model=args.model,
        yoloe_model_size=args.model_size,
        yoloe_confidence=args.yoloe_confidence,
        enable_spatial_analysis=not args.disable_spatial,
        enable_scene_analysis=not args.disable_scene,
        batch_size=args.batch_size,
        min_confidence_threshold=args.min_confidence,
        max_objects=args.max_objects,
        save_visualizations=not args.no_visualizations,
        save_detailed_json=not args.no_json,
        create_comparison=not args.no_comparison
    )


def main():
    """Main demonstration function"""
    
    parser = argparse.ArgumentParser(
        description="Enhanced Contextual Object Detection Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic enhanced detection
  python enhanced_contextual_detection.py --image kitchen.jpg --api-key sk-xxx
  
  # Custom configuration
  python enhanced_contextual_detection.py --image office.jpg --batch-size 3 --min-confidence 0.2
  
  # Scene analysis only (no spatial analysis)
  python enhanced_contextual_detection.py --image room.jpg --disable-spatial
  
  # Full verbose mode
  python enhanced_contextual_detection.py --image complex.jpg --verbose --max-objects 30
        """
    )
    
    # Required arguments
    parser.add_argument('--image', required=True, help='Path to input image')
    parser.add_argument('--api-key', help='OpenAI API key (or set OPENAI_API_KEY env var)')
    
    # Optional configuration
    parser.add_argument('--output-dir', default='output', help='Output directory (default: output)')
    parser.add_argument('--model', default='gpt-4o-mini', help='OpenAI model to use (default: gpt-4o-mini)')
    parser.add_argument('--model-size', choices=['s', 'm', 'l'], default='s', help='YOLOE model size (default: s)')
    parser.add_argument('--yoloe-confidence', type=float, default=0.3, help='YOLOE confidence threshold (default: 0.3)')
    parser.add_argument('--batch-size', type=int, default=5, help='Batch size for spatial analysis (default: 5)')
    parser.add_argument('--min-confidence', type=float, default=0.15, help='Minimum confidence for processing (default: 0.15)')
    parser.add_argument('--max-objects', type=int, default=25, help='Maximum objects for full analysis (default: 25)')
    
    # Feature toggles
    parser.add_argument('--disable-spatial', action='store_true', help='Disable spatial context analysis')
    parser.add_argument('--disable-scene', action='store_true', help='Disable scene context analysis')
    parser.add_argument('--no-visualizations', action='store_true', help='Skip visualization creation')
    parser.add_argument('--no-json', action='store_true', help='Skip JSON results saving')
    parser.add_argument('--no-comparison', action='store_true', help='Skip comparison visualization')
    
    # Debugging
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    parser.add_argument('--stats', action='store_true', help='Show detailed pipeline statistics')
    
    args = parser.parse_args()
    
    # Configure logging
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        for handler in logging.getLogger().handlers:
            handler.setLevel(logging.DEBUG)
    
    try:
        # Create demo configuration
        config = create_demo_config_from_args(args)
        
        # Initialize demo system
        demo = EnhancedDetectionDemo(config, args.output_dir)
        
        # Run enhanced detection
        results = demo.run_enhanced_detection(args.image)
        
        if results['success']:
            # Print comprehensive report
            print(results['comprehensive_report'])
            
            # Print file outputs
            print("\\n" + "=" * 40)
            print("OUTPUT FILES:")
            
            if results['visualization_paths']:
                for viz_type, path in results['visualization_paths'].items():
                    print(f"  {viz_type}: {Path(path).name}")
            
            if results['json_path']:
                print(f"  detailed_json: {Path(results['json_path']).name}")
            
            print(f"\\nAll outputs saved to: {args.output_dir}/")
            
            # Show pipeline statistics if requested
            if args.stats:
                stats = demo.get_pipeline_statistics()
                print("\\n" + "=" * 40)
                print("PIPELINE STATISTICS:")
                print(json.dumps(stats, indent=2))
            
            return 0
        else:
            print(f"\\n❌ Enhanced detection failed: {results.get('error', 'Unknown error')}")
            return 1
            
    except KeyboardInterrupt:
        print("\\n⚠️  Demo interrupted by user")
        return 1
        
    except Exception as e:
        logger.error(f"Demo failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        print(f"\\n❌ Demo failed: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())