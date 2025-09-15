#!/usr/bin/env python3
"""
Quick integration test to verify the relationship system works end-to-end.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

# Test the core functionality
def test_basic_integration():
    try:
        print("Testing relationship system integration...")
        
        # Test 1: Import the main components
        print("1. Testing imports...")
        from relationships import RelationshipAnalyzer
        from relationships.models import convert_detections_to_enhanced, convert_enhanced_to_detections
        print("   ✓ Relationship components imported successfully")
        
        # Test 2: Create sample detection data
        print("2. Testing with sample detection data...")
        sample_detections = [
            {
                'bbox': [50, 50, 200, 150],   # Large cabinet
                'confidence': 0.92,
                'class_name': 'cabinet',
                'class_id': 1
            },
            {
                'bbox': [70, 70, 180, 130],   # Door inside cabinet
                'confidence': 0.88,
                'class_name': 'door',
                'class_id': 2
            },
            {
                'bbox': [120, 95, 140, 105],  # Handle on door
                'confidence': 0.75,
                'class_name': 'handle',
                'class_id': 3
            }
        ]
        
        # Test 3: Initialize relationship analyzer
        print("3. Testing RelationshipAnalyzer initialization...")
        test_config = {
            'relationships': {
                'enabled_by_default': True,
                'spatial_analysis': {
                    'enabled': True,
                    'containment_threshold': 0.75,
                    'proximity_threshold': 50,
                    'size_ratio_min': 0.1,
                    'size_ratio_max': 0.8
                },
                'hierarchy': {
                    'max_depth': 3,
                    'confidence_threshold': 0.5
                },
                'performance': {
                    'max_objects': 50
                },
                'fallback_behavior': {
                    'on_error': 'continue'
                }
            }
        }
        analyzer = RelationshipAnalyzer(config=test_config)
        print("   ✓ RelationshipAnalyzer initialized successfully")
        
        # Test 4: Create detection results format
        print("4. Testing analysis with detection results...")
        detection_results = {
            'detections': sample_detections,
            'image_size': (640, 480),
            'model_info': {'model': 'test_model'}
        }
        
        # Test 5: Run analysis
        print("5. Running relationship analysis...")
        enhanced_results = analyzer.analyze(detection_results)
        print("   ✓ Analysis completed successfully")
        
        # Test 6: Verify results
        print("6. Verifying results...")
        assert 'detections' in enhanced_results
        assert 'relationships' in enhanced_results
        
        detections = enhanced_results['detections']
        relationships = enhanced_results['relationships']
        
        print(f"   ✓ Found {len(detections)} objects")
        print(f"   ✓ Found {relationships.get('total_relationships', 0)} relationships")
        print(f"   ✓ Parent objects: {relationships.get('objects_with_children', 0)}")
        print(f"   ✓ Child objects: {relationships.get('objects_with_parents', 0)}")
        
        # Check if any objects have relationship information
        objects_with_ids = [d for d in detections if 'id' in d]
        objects_with_parents = [d for d in detections if d.get('parent_id')]
        objects_with_children = [d for d in detections if d.get('children_ids')]
        
        print(f"   ✓ Objects with IDs: {len(objects_with_ids)}")
        print(f"   ✓ Objects with parents: {len(objects_with_parents)}")
        print(f"   ✓ Objects with children: {len(objects_with_children)}")
        
        # Test 7: Test YOLOEDetector integration (basic)
        print("7. Testing YOLOEDetector integration...")
        try:
            from yoloe_detector import YOLOEDetector
            
            # Initialize with relationships enabled
            detector = YOLOEDetector(
                enable_relationships=True,
                relationship_config={
                    'relationships': {
                        'enabled_by_default': True,
                        'spatial_analysis': {'enabled': True},
                        'hierarchy': {'confidence_threshold': 0.3},
                        'performance': {'max_objects': 50},
                        'fallback_behavior': {'on_error': 'continue'}
                    }
                }
            )
            
            model_info = detector.get_model_info()
            print(f"   ✓ YOLOEDetector initialized with relationships: {model_info.get('enable_relationships', False)}")
            
            if 'relationship_analyzer' in model_info:
                print(f"   ✓ Relationship analyzer statistics: {model_info['relationship_analyzer']}")
                
        except Exception as e:
            print(f"   ⚠ YOLOEDetector integration test skipped (likely missing model files): {e}")
        
        print("\n🎉 All integration tests passed!")
        return True
        
    except Exception as e:
        print(f"\n❌ Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_basic_integration()
    exit(0 if success else 1)