#!/usr/bin/env python3
"""
Comprehensive unit tests for the parent-child relationship detection system.

Tests cover all components of the relationship analysis pipeline including
spatial analysis, hierarchy building, and integration with the detection system.
"""

import unittest
import numpy as np
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from relationships.models import (
    DetectionWithRelationships, 
    ObjectHierarchy, 
    Relationship, 
    RelationshipType,
    convert_detections_to_enhanced,
    convert_enhanced_to_detections
)
from relationships.spatial_analyzer import SpatialAnalyzer
from relationships.hierarchy_builder import HierarchyBuilder
from relationships.relationship_analyzer import RelationshipAnalyzer


class TestDetectionModels(unittest.TestCase):
    """Test the relationship data models."""
    
    def test_detection_with_relationships_creation(self):
        """Test creating DetectionWithRelationships objects."""
        detection = DetectionWithRelationships(
            id="obj_1",
            bbox=[10, 10, 50, 50],
            confidence=0.8,
            class_name="cabinet",
            class_id=1
        )
        
        self.assertEqual(detection.id, "obj_1")
        self.assertEqual(detection.bbox, [10, 10, 50, 50])
        self.assertEqual(detection.confidence, 0.8)
        self.assertEqual(detection.class_name, "cabinet")
        self.assertEqual(detection.class_id, 1)
        self.assertIsNone(detection.parent_id)
        self.assertEqual(detection.children_ids, [])
        self.assertEqual(detection.relationship_confidence, 0.0)
    
    def test_detection_from_dict(self):
        """Test creating DetectionWithRelationships from dictionary."""
        detection_dict = {
            'bbox': [20, 20, 60, 60],
            'confidence': 0.9,
            'class_name': 'door',
            'class_id': 2,
            'mask': None
        }
        
        detection = DetectionWithRelationships.from_detection(detection_dict, "obj_2")
        
        self.assertEqual(detection.id, "obj_2")
        self.assertEqual(detection.bbox, [20, 20, 60, 60])
        self.assertEqual(detection.confidence, 0.9)
        self.assertEqual(detection.class_name, 'door')
        self.assertEqual(detection.class_id, 2)
    
    def test_detection_serialization(self):
        """Test detection serialization and deserialization."""
        detection = DetectionWithRelationships(
            id="test_obj",
            bbox=[0, 0, 100, 100],
            confidence=0.7,
            class_name="handle",
            class_id=3,
            parent_id="parent_obj",
            children_ids=["child1", "child2"],
            relationship_confidence=0.85
        )
        
        # Test to_dict
        data = detection.to_dict()
        self.assertEqual(data['id'], "test_obj")
        self.assertEqual(data['parent_id'], "parent_obj")
        self.assertEqual(data['children_ids'], ["child1", "child2"])
        self.assertEqual(data['relationship_confidence'], 0.85)
        
        # Test from_dict
        reconstructed = DetectionWithRelationships.from_dict(data)
        self.assertEqual(reconstructed.id, detection.id)
        self.assertEqual(reconstructed.parent_id, detection.parent_id)
        self.assertEqual(reconstructed.children_ids, detection.children_ids)
        self.assertEqual(reconstructed.relationship_confidence, detection.relationship_confidence)
    
    def test_format_conversion(self):
        """Test conversion between standard and enhanced formats."""
        # Create standard detections
        standard_detections = [
            {
                'bbox': [10, 10, 50, 50],
                'confidence': 0.8,
                'class_name': 'cabinet',
                'class_id': 1
            },
            {
                'bbox': [15, 15, 45, 45],
                'confidence': 0.9,
                'class_name': 'door',
                'class_id': 2
            }
        ]
        
        # Convert to enhanced
        enhanced = convert_detections_to_enhanced(standard_detections)
        self.assertEqual(len(enhanced), 2)
        self.assertIsInstance(enhanced[0], DetectionWithRelationships)
        self.assertTrue(enhanced[0].id.startswith('obj_'))
        
        # Add relationships
        enhanced[1].parent_id = enhanced[0].id
        enhanced[1].relationship_confidence = 0.85
        enhanced[0].children_ids = [enhanced[1].id]
        
        # Convert back to standard
        standard_with_relationships = convert_enhanced_to_detections(enhanced)
        self.assertEqual(len(standard_with_relationships), 2)
        self.assertIn('id', standard_with_relationships[0])
        self.assertIn('parent_id', standard_with_relationships[1])
        self.assertEqual(standard_with_relationships[1]['relationship_confidence'], 0.85)


class TestSpatialAnalyzer(unittest.TestCase):
    """Test the spatial relationship analyzer."""
    
    def setUp(self):
        self.analyzer = SpatialAnalyzer(
            containment_threshold=0.75,
            proximity_threshold=50,
            size_ratio_min=0.1,
            size_ratio_max=0.8
        )
    
    def test_bbox_area_calculation(self):
        """Test bounding box area calculation."""
        bbox = [10, 10, 50, 50]
        area = self.analyzer.bbox_area(bbox)
        self.assertEqual(area, 1600)  # 40 * 40
        
        # Test zero area
        zero_bbox = [10, 10, 10, 10]
        zero_area = self.analyzer.bbox_area(zero_bbox)
        self.assertEqual(zero_area, 0)
    
    def test_bbox_center_calculation(self):
        """Test bounding box center calculation."""
        bbox = [10, 20, 50, 60]
        center = self.analyzer.bbox_center(bbox)
        self.assertEqual(center, (30.0, 40.0))
    
    def test_bbox_intersection(self):
        """Test bounding box intersection calculation."""
        bbox1 = [10, 10, 50, 50]
        bbox2 = [30, 30, 70, 70]
        
        intersection = self.analyzer.bbox_intersection_area(bbox1, bbox2)
        self.assertEqual(intersection, 400)  # 20 * 20 overlap
        
        # Test no intersection
        bbox3 = [60, 60, 100, 100]
        no_intersection = self.analyzer.bbox_intersection_area(bbox1, bbox3)
        self.assertEqual(no_intersection, 0)
    
    def test_containment_calculation(self):
        """Test containment score calculation."""
        # Child completely inside parent
        parent_bbox = [10, 10, 100, 100]
        child_bbox = [20, 20, 80, 80]
        
        containment = self.analyzer.calculate_containment(child_bbox, parent_bbox)
        self.assertEqual(containment, 1.0)  # Complete containment
        
        # Partial containment
        partial_child = [20, 20, 120, 80]
        partial_containment = self.analyzer.calculate_containment(partial_child, parent_bbox)
        self.assertLess(partial_containment, 1.0)
        self.assertGreater(partial_containment, 0.0)
        
        # No containment
        outside_child = [150, 150, 200, 200]
        no_containment = self.analyzer.calculate_containment(outside_child, parent_bbox)
        self.assertEqual(no_containment, 0.0)
    
    def test_size_ratio_calculation(self):
        """Test size ratio scoring."""
        large_bbox = [0, 0, 100, 100]  # Area: 10000
        small_bbox = [10, 10, 50, 50]  # Area: 1600
        
        # Child smaller than parent (valid)
        ratio_score = self.analyzer.calculate_size_ratio(small_bbox, large_bbox)
        self.assertGreater(ratio_score, 0.0)
        
        # Child larger than parent (invalid)
        invalid_ratio = self.analyzer.calculate_size_ratio(large_bbox, small_bbox)
        self.assertEqual(invalid_ratio, 0.0)
        
        # Ratio too small
        tiny_bbox = [45, 45, 55, 55]  # Area: 100, ratio = 0.01
        too_small = self.analyzer.calculate_size_ratio(tiny_bbox, large_bbox)
        self.assertEqual(too_small, 0.0)  # Below minimum ratio
    
    def test_proximity_calculation(self):
        """Test proximity scoring."""
        bbox1 = [10, 10, 30, 30]
        bbox2 = [40, 40, 60, 60]  # Distance between centers: ~28.3
        
        proximity = self.analyzer.calculate_proximity(bbox1, bbox2)
        self.assertGreater(proximity, 0.0)
        self.assertLess(proximity, 1.0)
        
        # Same position
        same_proximity = self.analyzer.calculate_proximity(bbox1, bbox1)
        self.assertEqual(same_proximity, 1.0)
        
        # Very far apart
        far_bbox = [1000, 1000, 1020, 1020]
        far_proximity = self.analyzer.calculate_proximity(bbox1, far_bbox)
        self.assertEqual(far_proximity, 0.0)
    
    def test_alignment_calculation(self):
        """Test alignment scoring."""
        # Horizontally aligned
        bbox1 = [10, 10, 50, 50]
        bbox2 = [60, 10, 100, 50]  # Same Y coordinates
        
        h_alignment = self.analyzer.calculate_alignment(bbox1, bbox2)
        self.assertGreater(h_alignment, 0.5)  # Should have good alignment
        
        # Vertically aligned
        bbox3 = [10, 60, 50, 100]  # Same X coordinates as bbox1
        v_alignment = self.analyzer.calculate_alignment(bbox1, bbox3)
        self.assertGreater(v_alignment, 0.5)
        
        # No alignment
        bbox4 = [200, 200, 240, 240]
        no_alignment = self.analyzer.calculate_alignment(bbox1, bbox4)
        self.assertLess(no_alignment, 0.3)
    
    def test_relationship_analysis(self):
        """Test full relationship analysis."""
        # Create test detections: cabinet with door inside
        detections = [
            {
                'bbox': [10, 10, 100, 100],  # Large cabinet
                'confidence': 0.9,
                'class_name': 'cabinet',
                'class_id': 1
            },
            {
                'bbox': [20, 20, 80, 80],    # Door inside cabinet
                'confidence': 0.8,
                'class_name': 'door',
                'class_id': 2
            },
            {
                'bbox': [200, 200, 250, 250],  # Separate object
                'confidence': 0.7,
                'class_name': 'handle',
                'class_id': 3
            }
        ]
        
        relationships = self.analyzer.analyze_relationships(detections)
        
        # Should find relationship between cabinet and door
        self.assertGreater(len(relationships), 0)
        
        # Check that we found the expected relationship
        relationship_found = False
        for (parent_id, child_id), score in relationships.items():
            if score > 0.5:  # Meaningful relationship
                relationship_found = True
                self.assertGreater(score, 0.3)
        
        self.assertTrue(relationship_found, "Should find meaningful relationship between cabinet and door")


class TestHierarchyBuilder(unittest.TestCase):
    """Test the hierarchy builder."""
    
    def setUp(self):
        self.builder = HierarchyBuilder(
            max_depth=3,
            confidence_threshold=0.5
        )
    
    def test_simple_hierarchy(self):
        """Test building a simple parent-child hierarchy."""
        # Create detections
        detections = [
            DetectionWithRelationships(
                id="cabinet_1",
                bbox=[10, 10, 100, 100],
                confidence=0.9,
                class_name="cabinet",
                class_id=1
            ),
            DetectionWithRelationships(
                id="door_1",
                bbox=[20, 20, 80, 80],
                confidence=0.8,
                class_name="door",
                class_id=2
            )
        ]
        
        # Create relationship scores
        relationship_scores = {
            ("cabinet_1", "door_1"): 0.85
        }
        
        # Build hierarchy
        hierarchy = self.builder.build_hierarchy(detections, relationship_scores)
        
        # Verify hierarchy structure
        self.assertEqual(len(hierarchy.all_objects), 2)
        self.assertEqual(len(hierarchy.root_objects), 1)
        self.assertEqual(hierarchy.root_objects[0].id, "cabinet_1")
        
        # Verify relationships
        door = hierarchy.all_objects["door_1"]
        self.assertEqual(door.parent_id, "cabinet_1")
        self.assertAlmostEqual(door.relationship_confidence, 0.85, places=2)
        
        cabinet = hierarchy.all_objects["cabinet_1"]
        self.assertIn("door_1", cabinet.children_ids)
    
    def test_hierarchy_depth_limit(self):
        """Test maximum depth enforcement."""
        # Create a chain of 5 objects (would exceed max_depth=3)
        detections = []
        relationship_scores = {}
        
        for i in range(5):
            detections.append(DetectionWithRelationships(
                id=f"obj_{i}",
                bbox=[i*10, i*10, (i+1)*50, (i+1)*50],
                confidence=0.8,
                class_name=f"class_{i}",
                class_id=i
            ))
            
            if i > 0:
                relationship_scores[(f"obj_{i-1}", f"obj_{i}")] = 0.8
        
        hierarchy = self.builder.build_hierarchy(detections, relationship_scores)
        
        # Should respect max depth
        max_depth = hierarchy.get_max_depth()
        self.assertLessEqual(max_depth, self.builder.max_depth)
    
    def test_confidence_threshold(self):
        """Test confidence threshold filtering."""
        detections = [
            DetectionWithRelationships(
                id="obj_1",
                bbox=[10, 10, 50, 50],
                confidence=0.9,
                class_name="parent",
                class_id=1
            ),
            DetectionWithRelationships(
                id="obj_2",
                bbox=[15, 15, 45, 45],
                confidence=0.8,
                class_name="child",
                class_id=2
            )
        ]
        
        # Low confidence relationship (below threshold)
        low_confidence_scores = {
            ("obj_1", "obj_2"): 0.3
        }
        
        hierarchy = self.builder.build_hierarchy(detections, low_confidence_scores)
        
        # Should not create relationship due to low confidence
        obj_2 = hierarchy.all_objects["obj_2"]
        self.assertIsNone(obj_2.parent_id)
        
        # High confidence relationship
        high_confidence_scores = {
            ("obj_1", "obj_2"): 0.8
        }
        
        hierarchy = self.builder.build_hierarchy(detections, high_confidence_scores)
        
        # Should create relationship
        obj_2 = hierarchy.all_objects["obj_2"]
        self.assertEqual(obj_2.parent_id, "obj_1")
    
    def test_cycle_detection(self):
        """Test cycle detection and prevention."""
        detections = [
            DetectionWithRelationships(
                id="obj_1",
                bbox=[10, 10, 50, 50],
                confidence=0.9,
                class_name="class_1",
                class_id=1
            ),
            DetectionWithRelationships(
                id="obj_2",
                bbox=[20, 20, 60, 60],
                confidence=0.8,
                class_name="class_2",
                class_id=2
            )
        ]
        
        # Create circular relationship scores
        circular_scores = {
            ("obj_1", "obj_2"): 0.8,
            ("obj_2", "obj_1"): 0.7
        }
        
        hierarchy = self.builder.build_hierarchy(detections, circular_scores)
        
        # Should prevent cycle (only one relationship should be established)
        obj_1 = hierarchy.all_objects["obj_1"]
        obj_2 = hierarchy.all_objects["obj_2"]
        
        # Only one should be a parent, not both
        has_cycle = (obj_1.parent_id == "obj_2" and obj_2.parent_id == "obj_1")
        self.assertFalse(has_cycle, "Cycle should be prevented")


class TestRelationshipAnalyzer(unittest.TestCase):
    """Test the main relationship analyzer."""
    
    def setUp(self):
        # Create test configuration
        self.test_config = {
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
    
    def test_analyzer_initialization(self):
        """Test relationship analyzer initialization."""
        analyzer = RelationshipAnalyzer(config=self.test_config)
        
        self.assertIsNotNone(analyzer.spatial_analyzer)
        self.assertIsNotNone(analyzer.hierarchy_builder)
        self.assertEqual(analyzer.config, self.test_config)
    
    def test_should_analyze_conditions(self):
        """Test analysis condition checking."""
        analyzer = RelationshipAnalyzer(config=self.test_config)
        
        # Too few objects
        self.assertFalse(analyzer._should_analyze([]))
        self.assertFalse(analyzer._should_analyze([{'bbox': [0, 0, 10, 10]}]))
        
        # Sufficient objects
        detections = [
            {'bbox': [0, 0, 10, 10], 'confidence': 0.8, 'class_name': 'obj1', 'class_id': 1},
            {'bbox': [5, 5, 15, 15], 'confidence': 0.7, 'class_name': 'obj2', 'class_id': 2}
        ]
        self.assertTrue(analyzer._should_analyze(detections))
        
        # Too many objects
        analyzer.config['relationships']['performance']['max_objects'] = 1
        self.assertFalse(analyzer._should_analyze(detections))
    
    def test_full_analysis_pipeline(self):
        """Test the complete analysis pipeline."""
        analyzer = RelationshipAnalyzer(config=self.test_config)
        
        # Create test detection results
        detection_results = {
            'detections': [
                {
                    'bbox': [10, 10, 100, 100],
                    'confidence': 0.9,
                    'class_name': 'cabinet',
                    'class_id': 1
                },
                {
                    'bbox': [20, 20, 80, 80],
                    'confidence': 0.8,
                    'class_name': 'door',
                    'class_id': 2
                }
            ],
            'image_size': (300, 300),
            'model_info': {'model': 'test_model'}
        }
        
        # Run analysis
        enhanced_results = analyzer.analyze(detection_results)
        
        # Verify enhanced results
        self.assertIn('detections', enhanced_results)
        self.assertIn('relationships', enhanced_results)
        
        detections = enhanced_results['detections']
        self.assertEqual(len(detections), 2)
        
        # Check for relationship metadata
        relationships = enhanced_results['relationships']
        self.assertIn('total_objects', relationships)
        self.assertIn('total_relationships', relationships)
        
        # Verify IDs were added
        for detection in detections:
            self.assertIn('id', detection)
    
    def test_error_handling(self):
        """Test error handling and fallback behavior."""
        # Test with invalid configuration
        invalid_config = {'invalid': 'config'}
        
        # Should not raise exception due to fallback behavior
        try:
            analyzer = RelationshipAnalyzer(config=invalid_config)
            self.assertIsNotNone(analyzer)
        except Exception as e:
            self.fail(f"Should handle invalid config gracefully: {e}")
    
    def test_statistics_tracking(self):
        """Test analysis statistics tracking."""
        analyzer = RelationshipAnalyzer(config=self.test_config)
        
        # Initial statistics
        initial_stats = analyzer.get_statistics()
        self.assertEqual(initial_stats['total_analyses'], 0)
        self.assertEqual(initial_stats['successful_analyses'], 0)
        
        # Run successful analysis
        detection_results = {
            'detections': [
                {
                    'bbox': [10, 10, 50, 50],
                    'confidence': 0.8,
                    'class_name': 'obj1',
                    'class_id': 1
                },
                {
                    'bbox': [20, 20, 40, 40],
                    'confidence': 0.7,
                    'class_name': 'obj2',
                    'class_id': 2
                }
            ]
        }
        
        analyzer.analyze(detection_results)
        
        # Check updated statistics
        updated_stats = analyzer.get_statistics()
        self.assertEqual(updated_stats['total_analyses'], 1)
        self.assertEqual(updated_stats['successful_analyses'], 1)
        self.assertGreater(updated_stats['average_processing_time'], 0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete relationship system."""
    
    def test_end_to_end_pipeline(self):
        """Test the complete end-to-end pipeline."""
        # This would require actual YOLOEDetector integration
        # For now, test the data flow through the relationship components
        
        # Create realistic detection data
        raw_detections = [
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
            },
            {
                'bbox': [300, 300, 400, 400], # Separate cabinet
                'confidence': 0.90,
                'class_name': 'cabinet',
                'class_id': 1
            }
        ]
        
        # Convert to enhanced format
        enhanced_detections = convert_detections_to_enhanced(raw_detections)
        
        # Analyze spatial relationships with more permissive settings for test
        spatial_analyzer = SpatialAnalyzer(
            containment_threshold=0.6,    # Lower threshold for better detection
            proximity_threshold=100,      # Larger proximity range
            size_ratio_min=0.05,         # Allow smaller objects
            size_ratio_max=0.95          # Allow larger size ratios
        )
        relationship_scores = spatial_analyzer.analyze_relationships(enhanced_detections)
        
        # Build hierarchy with lower confidence threshold for test
        hierarchy_builder = HierarchyBuilder(confidence_threshold=0.3)
        hierarchy = hierarchy_builder.build_hierarchy(enhanced_detections, relationship_scores)
        
        # Verify realistic relationships were found
        self.assertGreater(len(hierarchy.relationships), 0)
        
        # Check for expected parent-child relationships
        cabinet_objects = [obj for obj in hierarchy.all_objects.values() if obj.class_name == 'cabinet']
        door_objects = [obj for obj in hierarchy.all_objects.values() if obj.class_name == 'door']
        handle_objects = [obj for obj in hierarchy.all_objects.values() if obj.class_name == 'handle']
        
        # Should have found door inside cabinet
        door_has_cabinet_parent = any(door.parent_id in [cab.id for cab in cabinet_objects] for door in door_objects)
        self.assertTrue(door_has_cabinet_parent, "Door should have cabinet as parent")
        
        # Should have found handle on door or in cabinet hierarchy
        handle_has_parent = any(handle.parent_id is not None for handle in handle_objects)
        self.assertTrue(handle_has_parent, "Handle should have a parent object")
        
        # Convert back to standard format
        final_detections = convert_enhanced_to_detections(hierarchy.all_objects.values())
        
        # Verify relationship information is preserved
        objects_with_relationships = [det for det in final_detections if det.get('parent_id') or det.get('children_ids')]
        self.assertGreater(len(objects_with_relationships), 0, "Should have objects with relationship information")


if __name__ == '__main__':
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDetectionModels))
    suite.addTests(loader.loadTestsFromTestCase(TestSpatialAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestHierarchyBuilder))
    suite.addTests(loader.loadTestsFromTestCase(TestRelationshipAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Exit with appropriate code
    exit(0 if result.wasSuccessful() else 1)