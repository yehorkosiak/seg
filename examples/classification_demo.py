#!/usr/bin/env python3
"""
Category Classification Demo

This script demonstrates the new category classification system that can
automatically categorize detected objects and determine if they are Personal
or Structural items.
"""

import sys
import os
from pathlib import Path
import json
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.classification import CategoryClassifier


def print_header(title):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def print_classification_result(result):
    """Print a single classification result in a formatted way."""
    print(f"📦 Object: {result.object_name}")
    print(f"🏷️  Category: {result.category}")
    print(f"🏠 Classification: {result.classification}")
    print(f"🎯 Confidence: {result.confidence:.2%}")
    print(f"⚡ Method: {result.method}")
    if result.matched_pattern:
        print(f"🔍 Pattern: {result.matched_pattern}")
    if result.reasoning:
        print(f"💭 Reasoning: {result.reasoning}")
    if result.processing_time_ms:
        print(f"⏱️  Time: {result.processing_time_ms:.1f}ms")
    print("-" * 40)


def demo_pattern_matching():
    """Demonstrate pattern matching capabilities."""
    print_header("Pattern Matching Demo")
    
    # Create classifier with LLM disabled to show pure pattern matching
    classifier = CategoryClassifier(enable_llm=False, enable_cache=False)
    
    test_objects = [
        "smart TV",
        "kitchen refrigerator", 
        "office chair",
        "decorative vase",
        "power drill",
        "dining table",
        "smartphone",
        "bathroom sink",
        "throw pillow",
        "coffee maker"
    ]
    
    print("Testing pattern matching on common household objects:")
    print()
    
    for obj_name in test_objects:
        result = classifier.classify_single_object(obj_name)
        print_classification_result(result)


def demo_batch_processing():
    """Demonstrate batch classification for efficiency."""
    print_header("Batch Processing Demo")
    
    classifier = CategoryClassifier(enable_llm=False, enable_cache=True)
    
    # Large batch of objects
    batch_objects = [
        "laptop computer", "sofa", "microwave", "wall clock", "hammer",
        "bed", "smartphone", "rug", "desk lamp", "vacuum cleaner",
        "bookshelf", "tablet", "coffee table", "potted plant", "drill",
        "armchair", "television", "kitchen knife", "picture frame", "toaster"
    ]
    
    print(f"Processing {len(batch_objects)} objects in batch:")
    print()
    
    start_time = time.time()
    results = classifier.classify_batch(batch_objects)
    processing_time = (time.time() - start_time) * 1000
    
    # Group results by category
    categories = {}
    for result in results:
        if result.category not in categories:
            categories[result.category] = []
        categories[result.category].append(result)
    
    # Display results grouped by category
    for category, items in categories.items():
        print(f"\n🏷️  {category} ({len(items)} items):")
        for item in items:
            classification_icon = "👤" if item.classification == "Personal" else "🏠"
            confidence_bar = "█" * int(item.confidence * 10)
            print(f"  {classification_icon} {item.object_name:<20} {confidence_bar:<10} {item.confidence:.1%}")
    
    print(f"\n⏱️  Total processing time: {processing_time:.1f}ms")
    print(f"📊 Average per object: {processing_time/len(batch_objects):.1f}ms")


def demo_statistics():
    """Demonstrate statistics and performance monitoring."""
    print_header("Statistics & Performance Monitoring")
    
    classifier = CategoryClassifier(enable_llm=False, enable_cache=True)
    
    # Perform various classifications
    test_scenarios = [
        ["TV", "laptop", "phone"],  # Electronics
        ["sofa", "chair", "table"],  # Furniture  
        ["fridge", "oven", "microwave"],  # Appliances
        ["painting", "vase", "clock"],  # Decor
        ["drill", "hammer", "saw"],  # Tools
        ["TV", "laptop", "TV"]  # Repeat for cache testing
    ]
    
    print("Running classification scenarios to generate statistics...")
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"  Scenario {i}: {', '.join(scenario)}")
        classifier.classify_batch(scenario)
    
    # Display comprehensive statistics
    stats = classifier.get_statistics()
    
    print("\n📊 Classification Statistics:")
    print(f"  Total Classifications: {stats['total_classifications']}")
    print(f"  Success Rate: {stats['success_rate']:.1f}%")
    print(f"  Pattern Matches: {stats['pattern_matches']} ({stats['pattern_match_rate']:.1f}%)")
    print(f"  Cache Hits: {stats['cache_hits']}")
    print(f"  Average Processing Time: {stats['average_processing_time_ms']:.1f}ms")
    
    if 'cache' in stats:
        cache_stats = stats['cache']
        print(f"\n💾 Cache Performance:")
        print(f"  Hit Rate: {cache_stats['hit_rate_percent']:.1f}%")
        print(f"  Cache Size: {cache_stats['cache_size']}/{cache_stats['max_size']}")
        print(f"  Total Requests: {cache_stats['total_requests']}")


def demo_context_awareness():
    """Demonstrate context-aware classification."""
    print_header("Context-Aware Classification")
    
    classifier = CategoryClassifier(enable_llm=False, enable_cache=True)
    
    # Same object in different contexts
    test_cases = [
        ("monitor", {"room": "office", "size": "large"}),
        ("monitor", {"room": "bedroom", "size": "small"}),
        ("chair", {"room": "dining_room", "built_in": False}),
        ("chair", {"room": "kitchen", "built_in": True}),
    ]
    
    print("Testing context-aware classification:")
    print("(Note: Without LLM, context mainly affects caching)")
    print()
    
    for obj_name, context in test_cases:
        result = classifier.classify_single_object(obj_name, context)
        
        print(f"📦 {obj_name} in {context}")
        print(f"   → {result.category} | {result.classification} ({result.confidence:.1%})")
        print()


def demo_cost_estimation():
    """Demonstrate cost estimation for LLM usage."""
    print_header("Cost Estimation (LLM Integration)")
    
    # Note: This creates a classifier but won't actually make LLM calls without API key
    try:
        classifier = CategoryClassifier(
            enable_llm=True,  # Enable but won't work without API key
            enable_cache=True
        )
        
        # Estimate costs for different scenarios
        scenarios = [
            (10, 0.9, "High pattern match rate"),
            (10, 0.7, "Medium pattern match rate"), 
            (10, 0.5, "Low pattern match rate"),
            (100, 0.8, "Large batch with good patterns"),
            (1000, 0.6, "Very large batch, more LLM needed")
        ]
        
        print("Cost estimation for different scenarios:")
        print("(Estimates based on pattern matching efficiency)")
        print()
        
        for num_objects, pattern_rate, description in scenarios:
            if hasattr(classifier, 'estimate_classification_cost'):
                cost_info = classifier.estimate_classification_cost(num_objects, pattern_rate)
                if 'error' not in cost_info:
                    print(f"📋 {description}:")
                    print(f"   Objects: {cost_info['total_objects']}")
                    print(f"   Pattern Matches: {cost_info['pattern_matches']}")
                    print(f"   LLM Needed: {cost_info['llm_classifications']}")
                    print(f"   Estimated Cost: ${cost_info['estimated_cost_usd']:.4f}")
                    print()
                else:
                    print(f"📋 {description}: LLM not available")
                    break
    
    except Exception as e:
        print("LLM integration demo skipped (requires OpenAI API key)")
        print(f"Error: {e}")
        print()
        print("To enable LLM features:")
        print("1. Set OPENAI_API_KEY environment variable")
        print("2. Run with: OPENAI_API_KEY='your-key' python classification_demo.py")


def demo_configuration():
    """Demonstrate configuration management."""
    print_header("Configuration Management")
    
    classifier = CategoryClassifier()
    
    # Display configuration summary
    config_summary = classifier.config_manager.get_config_summary()
    
    print("📋 Current Configuration:")
    print(f"   Version: {config_summary['version']}")
    print(f"   Categories: {len(config_summary['categories'])}")
    print(f"   Total Patterns: {config_summary['total_patterns']}")
    print(f"   Config File: {config_summary['config_path']}")
    print()
    
    print("🏷️  Available Categories:")
    for category, count in config_summary['pattern_counts'].items():
        print(f"   {category}: {count} patterns")
    print()
    
    # Show pattern examples
    categories = classifier.config_manager.get_categories()
    print("🔍 Pattern Examples:")
    for category in categories[:3]:  # Show first 3 categories
        category_info = classifier.config_manager.get_category_info(category)
        if category_info and category_info.patterns:
            example_patterns = category_info.patterns[:2]  # First 2 patterns
            print(f"   {category}:")
            for pattern in example_patterns:
                # Remove regex symbols for readability
                clean_pattern = pattern.replace(r'\b', '').replace('\\s*', ' ')
                print(f"     • {clean_pattern}")
    print()


def main():
    """Run all demonstrations."""
    print("🏠 SegmentationPH Category Classification System Demo")
    print("=" * 60)
    print("This demo showcases the intelligent object categorization system")
    print("that classifies household items as Personal or Structural.")
    
    try:
        # Run all demos
        demo_configuration()
        demo_pattern_matching()
        demo_batch_processing()
        demo_context_awareness()
        demo_statistics()
        demo_cost_estimation()
        
        print_header("Demo Complete!")
        print("✅ All classification features demonstrated successfully")
        print()
        print("Next steps:")
        print("• Integrate with YOLOE detection using EnhancedYOLOEDetector")
        print("• Add OpenAI API key for LLM fallback functionality")
        print("• Customize categories in config/categories.json")
        print("• Run tests with: pytest tests/test_classification.py")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()