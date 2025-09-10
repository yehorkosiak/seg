#!/usr/bin/env python3
"""
Test script for the Vision Pipeline - demonstrates YOLOE + GPT Vision integration
"""

import os
import json
import argparse
from typing import Optional
from src.vision import VisionPipeline
from src.vision.pipeline import VisionConfig
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


def test_pipeline(image_path: str, api_key: Optional[str] = None):
    """
    Test the vision pipeline on an image
    
    Args:
        image_path: Path to test image
        api_key: OpenAI API key (optional, will use env var if not provided)
    """
    print("\n" + "="*60)
    print("🎯 VISION PIPELINE TEST")
    print("="*60)
    
    # Configure pipeline
    config = VisionConfig(
        use_context=True,
        batch_small_objects=True,
        max_batch_size=6,
        confidence_threshold=0.1,
        vision_threshold=0.7,
        api_key=api_key,
        model="gpt-4o-mini",  # Use mini model for cost efficiency
        save_debug_images=True
    )
    
    # Initialize pipeline
    print("\n📦 Initializing Vision Pipeline...")
    pipeline = VisionPipeline(config)
    
    # Check if Vision API is available
    if not pipeline.vision_client:
        print("\n⚠️  WARNING: OpenAI API key not found!")
        print("The pipeline will run with YOLOE only (no Vision enhancement)")
        print("\nTo enable Vision API:")
        print("1. Set environment variable: export OPENAI_API_KEY='your-key'")
        print("2. Or pass it directly: --api-key 'your-key'")
        print("\n" + "-"*60)
    else:
        print("✅ Vision API configured and ready")
    
    # Process image
    print(f"\n🖼️  Processing image: {image_path}")
    print("-"*60)
    
    try:
        results = pipeline.process_image(image_path)
        
        # Display results
        print("\n📊 RESULTS")
        print("="*60)
        
        # Scene context
        if results.get('scene_context'):
            print("\n🏠 Scene Context:")
            ctx = results['scene_context']
            print(f"  Type: {ctx.get('scene_type', 'unknown')}")
            print(f"  Description: {ctx.get('description', 'N/A')[:100]}...")
            print(f"  Activity: {ctx.get('activity', 'N/A')}")
            if ctx.get('regions'):
                print(f"  Regions: {', '.join(ctx['regions'][:3])}")
        
        # Objects
        print(f"\n📦 Detected Objects: {len(results['objects'])}")
        print("-"*40)
        
        # Show top 10 objects
        for i, obj in enumerate(results['objects'][:10]):
            print(f"\nObject #{i+1}:")
            print(f"  Final Name: {obj['final_name']}")
            print(f"  Confidence: {obj['combined_confidence']:.1%}")
            print(f"  Source: {obj['name_source']}")
            
            if obj['descriptions'].get('vision'):
                print(f"  Vision: {obj['descriptions']['vision'][:80]}...")
            
            if obj['attributes']:
                attrs = [f"{k}={v}" for k, v in obj['attributes'].items() if v]
                if attrs:
                    print(f"  Attributes: {', '.join(attrs)}")
            
            if obj.get('spatial_region'):
                print(f"  Location: {obj['spatial_region']}")
        
        if len(results['objects']) > 10:
            print(f"\n... and {len(results['objects']) - 10} more objects")
        
        # Metrics
        print("\n📈 Metrics:")
        metrics = results.get('metrics', {})
        print(f"  Total Objects: {metrics.get('total_objects', 0)}")
        print(f"  Vision Enhanced: {metrics.get('vision_enhanced', 0)}")
        print(f"  Average Confidence: {metrics.get('avg_confidence', 0):.1%}")
        print(f"  High Confidence (>80%): {metrics.get('high_confidence', 0)}")
        print(f"  Low Confidence (<50%): {metrics.get('low_confidence', 0)}")
        
        # Statistics
        print("\n💰 API Usage:")
        stats = results.get('statistics', {})
        print(f"  API Calls Made: {stats.get('api_calls', 0)}")
        print(f"  YOLOE Only: {stats.get('yoloe_only', 0)} objects")
        print(f"  Vision Enhanced: {stats.get('vision_enhanced', 0)} objects")
        print(f"  Estimated Cost: ${stats.get('estimated_cost', 0):.3f}")
        
        # Optimization
        if stats.get('api_calls', 0) > 0:
            traditional = len(results['objects']) + 1
            actual = stats['api_calls']
            savings = ((traditional - actual) / traditional) * 100
            print(f"  Optimization: {savings:.0f}% fewer API calls vs traditional")
        
        # Insights
        if results.get('insights'):
            print("\n💡 Insights:")
            for insight in results['insights']:
                print(f"  • {insight}")
        
        # Save results to file
        output_file = image_path.replace('.jpg', '_vision_results.json').replace('.png', '_vision_results.json')
        with open(output_file, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_results = json.loads(json.dumps(results, default=str))
            json.dump(serializable_results, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)
    print("✅ Pipeline test complete!")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Test the Vision Pipeline")
    parser.add_argument(
        "image",
        nargs="?",
        default="/Users/treytrusko/Downloads/Kitchen Room Scan 1.jpg",
        help="Path to image file"
    )
    parser.add_argument(
        "--api-key",
        help="OpenAI API key (optional, uses env var if not provided)"
    )
    
    args = parser.parse_args()
    
    # Check if image exists
    if not os.path.exists(args.image):
        print(f"❌ Image not found: {args.image}")
        
        # Try alternative paths
        alternatives = [
            "/Users/treytrusko/Playing/SegmentationPH/IMG_8123.jpg",
            "IMG_8123.jpg"
        ]
        
        for alt in alternatives:
            if os.path.exists(alt):
                print(f"✅ Using alternative: {alt}")
                args.image = alt
                break
        else:
            print("Please provide a valid image path")
            return
    
    test_pipeline(args.image, args.api_key)


if __name__ == "__main__":
    main()