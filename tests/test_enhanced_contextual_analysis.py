#!/usr/bin/env python3
"""
Integration Tests for Enhanced Contextual Analysis System

Tests the complete enhanced contextual object analysis workflow including:
- Spatial context extraction
- Object-to-scene mapping 
- Enhanced pipeline integration
- Knowledge synthesis
- Performance validation

Run with: python -m pytest tests/test_enhanced_contextual_analysis.py -v
"""

import pytest
import sys
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch
import numpy as np
import cv2
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.vision.spatial_context_analyzer import SpatialContextAnalyzer, SpatialContextConfig
    from src.vision.enhanced_pipeline import EnhancedVisionPipeline, EnhancedPipelineConfig
    from examples.enhanced_contextual_detection import EnhancedDetectionDemo, DemoConfig
except ImportError as e:
    pytest.skip(f"Cannot import required modules: {e}", allow_module_level=True)


class MockObject:
    """Mock detected object for testing"""
    
    def __init__(self, obj_id: int, bbox: List[float], class_name: str, confidence: float):
        self.id = obj_id
        self.bbox = bbox
        self.yoloe_class = class_name
        self.yoloe_confidence = confidence
        self.mask = None


class MockConfig:
    """Mock configuration for testing"""
    
    def __init__(self):
        self.model = "gpt-4o-mini"
        self.api_timeout = 30
        self.max_retries = 2


@pytest.fixture
def mock_config():
    """Create mock configuration"""
    return MockConfig()


@pytest.fixture
def mock_vision_client():
    """Create mock OpenAI vision client"""
    client = Mock()
    
    # Mock response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = """
OBJECT IDENTIFICATION:
- This is a coffee mug
- Confidence: 85%

CONTEXTUAL CLUES:
- Located on kitchen counter near coffee maker
- Next to sugar container and spoons
- Positioned for easy access during morning routine

REFINED LABEL:
- coffee mug

SPATIAL ANALYSIS:
- Located in center-right of kitchen counter
- Positioned between coffee maker and utensil holder

CONFIDENCE REASONING:
- Context strongly supports coffee mug identification
- Spatial positioning consistent with morning beverage preparation
"""
    
    client.chat.completions.create.return_value = mock_response
    return client


@pytest.fixture
def sample_objects():
    """Create sample objects for testing"""
    return [
        MockObject(0, [100, 100, 200, 200], "cup", 0.8),
        MockObject(1, [300, 150, 400, 250], "bottle", 0.6),
        MockObject(2, [50, 300, 150, 400], "bowl", 0.9)
    ]


@pytest.fixture
def sample_scene_context():
    """Create sample scene context"""
    return {
        'scene_type': 'kitchen',
        'description': 'Modern kitchen with appliances and utensils',
        'activity': 'food preparation',
        'regions': ['counter area', 'cooking area'],
        'relationships': ['cup near coffee maker', 'bowl on counter'],
        'spatial_regions': {
            'center': [0, 1],
            'left': [2]
        }
    }


@pytest.fixture
def test_image():
    """Create a test image"""
    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
        # Create simple test image
        image = np.ones((400, 600, 3), dtype=np.uint8) * 128  # Gray image
        
        # Add some colored rectangles to simulate objects
        cv2.rectangle(image, (100, 100), (200, 200), (255, 0, 0), -1)  # Blue rectangle
        cv2.rectangle(image, (300, 150), (400, 250), (0, 255, 0), -1)  # Green rectangle
        cv2.rectangle(image, (50, 300), (150, 400), (0, 0, 255), -1)   # Red rectangle
        
        cv2.imwrite(f.name, image)
        yield f.name
        
    # Cleanup
    Path(f.name).unlink(missing_ok=True)


class TestSpatialContextAnalyzer:
    """Test spatial context analyzer functionality"""
    
    def test_initialization(self, mock_config):
        """Test spatial context analyzer initialization"""
        spatial_config = SpatialContextConfig()
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        assert analyzer.config == mock_config
        assert analyzer.spatial_config == spatial_config
        assert analyzer.timeout == 30
        assert analyzer.max_retries == 2
    
    def test_object_filtering(self, mock_config, sample_objects):
        """Test object filtering by confidence"""
        spatial_config = SpatialContextConfig(confidence_threshold=0.7)
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        filtered = analyzer._filter_objects_by_confidence(sample_objects)
        
        # Should keep objects with confidence >= 0.7
        assert len(filtered) == 2  # cup (0.8) and bowl (0.9)
        assert filtered[0].yoloe_confidence >= 0.7
        assert filtered[1].yoloe_confidence >= 0.7
    
    def test_object_batching(self, mock_config, sample_objects):
        """Test object batching for processing"""
        spatial_config = SpatialContextConfig(batch_size=2)
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        batches = analyzer._create_object_batches(sample_objects)
        
        assert len(batches) == 2  # 3 objects with batch_size=2 → 2 batches
        assert len(batches[0]) == 2
        assert len(batches[1]) == 1
    
    def test_contextual_crop_creation(self, mock_config, sample_objects, test_image):
        """Test contextual crop creation"""
        spatial_config = SpatialContextConfig()
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        # Load test image
        image = cv2.imread(test_image)
        obj = sample_objects[0]  # cup object
        
        context_crop, crop_info = analyzer._create_contextual_crop(image, obj, 0)
        
        # Verify crop was created
        assert context_crop is not None
        assert context_crop.shape[0] > 0 and context_crop.shape[1] > 0
        
        # Verify crop metadata
        assert 'crop_bounds' in crop_info
        assert 'object_bounds_in_crop' in crop_info
        assert 'context_padding' in crop_info
        assert 'crop_size' in crop_info
    
    def test_spatial_reference_creation(self, mock_config, sample_objects, test_image):
        """Test spatial reference image creation"""
        spatial_config = SpatialContextConfig()
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        # Load test image
        image = cv2.imread(test_image)
        obj = sample_objects[0]
        
        spatial_ref = analyzer._create_spatial_reference_single(image, obj, 0)
        
        # Verify spatial reference was created
        assert spatial_ref is not None
        assert spatial_ref.shape[0] > 0 and spatial_ref.shape[1] > 0
        
        # Should be smaller than original due to scaling
        assert spatial_ref.shape[0] <= 400
        assert spatial_ref.shape[1] <= 400
    
    def test_confidence_score_calculation(self, mock_config):
        """Test confidence score calculation"""
        spatial_config = SpatialContextConfig()
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        # Mock object and analysis
        obj = MockObject(0, [100, 100, 200, 200], "cup", 0.7)
        analysis = {'confidence': 85}  # 85% confidence from vision API
        
        scores = analyzer._calculate_confidence_scores(obj, analysis)
        
        assert 'yoloe_confidence' in scores
        assert 'vision_confidence' in scores
        assert 'combined_confidence' in scores
        assert 'confidence_delta' in scores
        
        assert scores['yoloe_confidence'] == 0.7
        assert scores['vision_confidence'] == 0.85
        assert 0 < scores['combined_confidence'] < 1
        assert scores['confidence_delta'] >= 0
    
    @patch('src.vision.spatial_context_analyzer.image_optimizer')
    def test_image_to_base64_conversion(self, mock_optimizer, mock_config):
        """Test image to base64 conversion"""
        mock_optimizer.optimize_for_vision_api.return_value = "base64_encoded_image"
        
        spatial_config = SpatialContextConfig()
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        # Create test image
        test_image = np.ones((100, 100, 3), dtype=np.uint8)
        
        result = analyzer._image_to_base64(test_image)
        
        assert result == "base64_encoded_image"
        mock_optimizer.optimize_for_vision_api.assert_called_once()


class TestEnhancedVisionPipeline:
    """Test enhanced vision pipeline functionality"""
    
    def test_initialization(self, mock_config, mock_vision_client):
        """Test pipeline initialization"""
        pipeline_config = EnhancedPipelineConfig()
        pipeline = EnhancedVisionPipeline(mock_config, mock_vision_client, pipeline_config)
        
        assert pipeline.config == mock_config
        assert pipeline.vision_client == mock_vision_client
        assert pipeline.pipeline_config == pipeline_config
        assert hasattr(pipeline, 'context_analyzer')
        assert hasattr(pipeline, 'spatial_analyzer')
        assert hasattr(pipeline, 'knowledge_synthesizer')
    
    def test_object_preparation(self, mock_config, mock_vision_client, sample_objects):
        """Test object preparation and filtering"""
        pipeline_config = EnhancedPipelineConfig(min_confidence_threshold=0.7)
        pipeline = EnhancedVisionPipeline(mock_config, mock_vision_client, pipeline_config)
        
        prepared_objects = pipeline._prepare_objects_for_analysis(sample_objects)
        
        # Should filter by confidence threshold
        assert len(prepared_objects) == 2  # cup (0.8) and bowl (0.9)
    
    def test_large_scene_optimization(self, mock_config, mock_vision_client):
        """Test optimization for large scenes"""
        pipeline_config = EnhancedPipelineConfig(
            min_confidence_threshold=0.1,
            max_objects_for_full_analysis=2
        )
        pipeline = EnhancedVisionPipeline(mock_config, mock_vision_client, pipeline_config)
        
        # Create many objects
        many_objects = [
            MockObject(i, [i*10, i*10, (i+1)*10, (i+1)*10], f"object_{i}", 0.5 + i*0.1)
            for i in range(5)
        ]
        
        prepared_objects = pipeline._prepare_objects_for_analysis(many_objects)
        
        # Should limit to max_objects_for_full_analysis
        assert len(prepared_objects) == 2
        
        # Should keep highest confidence objects
        assert prepared_objects[0].yoloe_confidence >= prepared_objects[1].yoloe_confidence
    
    def test_basic_enhanced_objects_creation(self, mock_config, mock_vision_client, sample_objects):
        """Test creation of basic enhanced objects when spatial analysis is disabled"""
        pipeline_config = EnhancedPipelineConfig(enable_spatial_analysis=False)
        pipeline = EnhancedVisionPipeline(mock_config, mock_vision_client, pipeline_config)
        
        enhanced_objects = pipeline._create_basic_enhanced_objects(sample_objects)
        
        assert len(enhanced_objects) == len(sample_objects)
        
        for i, enhanced_obj in enumerate(enhanced_objects):
            assert enhanced_obj['object_id'] == i + 1
            assert enhanced_obj['original_object'] == sample_objects[i]
            assert 'contextual_analysis' in enhanced_obj
            assert 'confidence_scores' in enhanced_obj
            assert enhanced_obj['spatial_info']['disabled'] is True
    
    def test_performance_metrics_calculation(self, mock_config, mock_vision_client, sample_objects):
        """Test enhancement performance analysis"""
        pipeline = EnhancedVisionPipeline(mock_config, mock_vision_client)
        
        # Create mock enhanced results
        enhanced_results = {
            'objects': [
                {
                    'id': 1,
                    'original_label': 'cup',
                    'refined_label': 'coffee mug',  # Label changed
                    'combined_confidence': 0.9,
                    'yoloe_confidence': 0.8
                },
                {
                    'id': 2,
                    'original_label': 'bottle',
                    'refined_label': 'bottle',  # No change
                    'combined_confidence': 0.7,
                    'yoloe_confidence': 0.6
                }
            ]
        }
        
        metrics = pipeline._analyze_enhancement_performance(sample_objects[:2], enhanced_results)
        
        assert metrics['total_objects'] == 2
        assert metrics['label_changes'] == 1  # Only cup → coffee mug
        assert metrics['confidence_improvements'] == 2  # Both had confidence boost
        assert metrics['label_change_rate'] == 0.5
        assert metrics['confidence_improvement_rate'] == 1.0
    
    def test_fallback_results_creation(self, mock_config, mock_vision_client, sample_objects):
        """Test fallback results creation on pipeline failure"""
        pipeline = EnhancedVisionPipeline(mock_config, mock_vision_client)
        
        fallback_results = pipeline._create_fallback_results(
            "/test/image.jpg", sample_objects, {}, "Test error"
        )
        
        assert fallback_results['image_path'] == "/test/image.jpg"
        assert fallback_results['original_object_count'] == len(sample_objects)
        assert 'processing_stages' in fallback_results
        assert fallback_results['processing_stages']['error'] == "Test error"
        
        # Check enhanced results structure
        enhanced_results = fallback_results['enhanced_results']
        assert len(enhanced_results['objects']) == len(sample_objects)
        assert enhanced_results['synthesis_type'] == 'fallback'


class TestEnhancedDetectionDemo:
    """Test enhanced detection demo functionality"""
    
    @pytest.fixture
    def demo_config(self):
        """Create demo configuration for testing"""
        return DemoConfig(
            api_key="test_key",
            enable_spatial_analysis=True,
            enable_scene_analysis=True,
            batch_size=2,
            save_visualizations=False,
            save_detailed_json=False
        )
    
    @pytest.fixture
    def temp_output_dir(self):
        """Create temporary output directory"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    def test_demo_initialization(self, demo_config, temp_output_dir):
        """Test demo initialization"""
        with patch('examples.enhanced_contextual_detection.YOLOEDetector'), \
             patch('examples.enhanced_contextual_detection.OpenAI'), \
             patch('examples.enhanced_contextual_detection.EnhancedVisionPipeline'), \
             patch('examples.enhanced_contextual_detection.Visualizer'):
            
            demo = EnhancedDetectionDemo(demo_config, temp_output_dir)
            
            assert demo.config == demo_config
            assert Path(demo.output_dir) == Path(temp_output_dir)
            assert hasattr(demo, 'detector')
            assert hasattr(demo, 'vision_client')
            assert hasattr(demo, 'pipeline')
            assert hasattr(demo, 'visualizer')
    
    def test_object_conversion(self, demo_config, temp_output_dir):
        """Test YOLOE detection to object conversion"""
        with patch('examples.enhanced_contextual_detection.YOLOEDetector'), \
             patch('examples.enhanced_contextual_detection.OpenAI'), \
             patch('examples.enhanced_contextual_detection.EnhancedVisionPipeline'), \
             patch('examples.enhanced_contextual_detection.Visualizer'):
            
            demo = EnhancedDetectionDemo(demo_config, temp_output_dir)
            
            # Mock YOLOE detections
            detections = [
                {
                    'bbox': [100, 100, 200, 200],
                    'class_name': 'cup',
                    'confidence': 0.8
                },
                {
                    'bbox': [300, 150, 400, 250],
                    'class_name': 'bottle',
                    'confidence': 0.6
                }
            ]
            
            objects = demo._convert_to_objects(detections)
            
            assert len(objects) == 2
            assert objects[0].yoloe_class == 'cup'
            assert objects[0].yoloe_confidence == 0.8
            assert objects[1].yoloe_class == 'bottle'
            assert objects[1].yoloe_confidence == 0.6
    
    def test_comprehensive_report_generation(self, demo_config, temp_output_dir):
        """Test comprehensive report generation"""
        with patch('examples.enhanced_contextual_detection.YOLOEDetector'), \
             patch('examples.enhanced_contextual_detection.OpenAI'), \
             patch('examples.enhanced_contextual_detection.EnhancedVisionPipeline'), \
             patch('examples.enhanced_contextual_detection.Visualizer'):
            
            demo = EnhancedDetectionDemo(demo_config, temp_output_dir)
            
            # Mock enhanced results
            enhanced_results = {
                'original_object_count': 3,
                'processed_object_count': 2,
                'scene_context': {
                    'scene_type': 'kitchen',
                    'description': 'Modern kitchen with appliances',
                    'activity': 'food preparation'
                },
                'performance_metrics': {
                    'label_changes': 1,
                    'confidence_improvements': 2,
                    'label_change_rate': 0.5,
                    'average_confidence_delta': 0.15
                },
                'enhanced_results': {
                    'objects': [
                        {
                            'id': 1,
                            'original_label': 'cup',
                            'refined_label': 'coffee mug',
                            'yoloe_confidence': 0.7,
                            'combined_confidence': 0.9
                        }
                    ],
                    'insights': ['Enhanced contextual analysis provided improvements']
                },
                'enhancement_summary': {
                    'overall_success': True,
                    'processing_efficiency': {
                        'objects_per_second': 2.5,
                        'processing_ratio': 0.67
                    }
                }
            }
            
            report = demo._generate_comprehensive_report(
                Path("test_image.jpg"),
                {},  # yoloe_results
                enhanced_results,
                1.5  # processing_time
            )
            
            assert "ENHANCED CONTEXTUAL DETECTION ANALYSIS REPORT" in report
            assert "kitchen" in report.lower()
            assert "1.5 seconds" in report
            assert "Label Changes: 1/2" in report
            assert "SUCCESS" in report


class TestIntegrationWorkflow:
    """Test complete integration workflow"""
    
    @pytest.fixture
    def integration_setup(self, mock_config, mock_vision_client, sample_objects, sample_scene_context):
        """Setup for integration tests"""
        return {
            'config': mock_config,
            'vision_client': mock_vision_client,
            'objects': sample_objects,
            'scene_context': sample_scene_context
        }
    
    def test_complete_spatial_analysis_workflow(self, integration_setup, test_image):
        """Test complete spatial analysis workflow"""
        setup = integration_setup
        
        # Initialize spatial analyzer
        spatial_config = SpatialContextConfig(batch_size=2)
        analyzer = SpatialContextAnalyzer(setup['config'], spatial_config)
        
        # Run complete analysis (mocked API calls)
        with patch.object(analyzer, '_call_vision_api_with_retry') as mock_api:
            mock_api.return_value = """
REFINED LABEL:
- coffee mug

CONFIDENCE REASONING:
- 90% confident based on context
"""
            
            enhanced_objects = analyzer.analyze_objects_with_spatial_context(
                test_image, setup['objects'], setup['scene_context'], setup['vision_client']
            )
            
            # Verify results structure
            assert len(enhanced_objects) > 0
            
            for enhanced_obj in enhanced_objects:
                assert 'object_id' in enhanced_obj
                assert 'original_object' in enhanced_obj
                assert 'contextual_analysis' in enhanced_obj
                assert 'confidence_scores' in enhanced_obj
                
                # Verify analysis structure
                analysis = enhanced_obj['contextual_analysis']
                assert 'refined_label' in analysis
                assert 'confidence' in analysis
                
                # Verify confidence scores
                scores = enhanced_obj['confidence_scores']
                assert 'yoloe_confidence' in scores
                assert 'vision_confidence' in scores
                assert 'combined_confidence' in scores
    
    def test_complete_pipeline_workflow(self, integration_setup, test_image):
        """Test complete enhanced pipeline workflow"""
        setup = integration_setup
        
        # Initialize pipeline
        pipeline_config = EnhancedPipelineConfig(batch_size=2)
        pipeline = EnhancedVisionPipeline(setup['config'], setup['vision_client'], pipeline_config)
        
        # Mock the spatial analyzer to avoid actual API calls
        with patch.object(pipeline.spatial_analyzer, 'analyze_objects_with_spatial_context') as mock_spatial:
            # Mock spatial analysis results
            mock_spatial.return_value = [
                {
                    'object_id': 1,
                    'original_object': setup['objects'][0],
                    'contextual_analysis': {
                        'refined_label': 'coffee mug',
                        'confidence': 90,
                        'spatial_analysis': 'Located on kitchen counter',
                        'reasoning': 'Context supports coffee mug identification'
                    },
                    'confidence_scores': {
                        'yoloe_confidence': 0.8,
                        'vision_confidence': 0.9,
                        'combined_confidence': 0.86,
                        'confidence_delta': 0.1
                    }
                }
            ]
            
            # Mock scene analysis
            with patch.object(pipeline.context_analyzer, 'analyze_scene') as mock_scene:
                mock_scene.return_value = setup['scene_context']
                
                # Run complete pipeline
                results = pipeline.process_image_with_enhanced_context(
                    test_image, setup['objects'], {'model': 'yoloe-v8s'}
                )
                
                # Verify results structure
                assert 'enhanced_results' in results
                assert 'performance_metrics' in results
                assert 'enhancement_summary' in results
                
                # Verify enhancement results
                enhanced_results = results['enhanced_results']
                assert 'objects' in enhanced_results
                assert len(enhanced_results['objects']) > 0
                
                # Verify performance metrics
                metrics = results['performance_metrics']
                assert 'total_objects' in metrics
                assert 'label_changes' in metrics
                assert 'confidence_improvements' in metrics


# Performance benchmarks
class TestPerformanceBenchmarks:
    """Performance benchmark tests"""
    
    def test_spatial_analyzer_performance(self, mock_config, mock_vision_client, test_image):
        """Test spatial analyzer performance with varying object counts"""
        spatial_config = SpatialContextConfig(batch_size=3)
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        # Test with different object counts
        object_counts = [1, 5, 10, 20]
        
        for count in object_counts:
            objects = [
                MockObject(i, [i*20, i*20, (i+1)*20, (i+1)*20], f"object_{i}", 0.7)
                for i in range(count)
            ]
            
            with patch.object(analyzer, '_run_contextual_analysis') as mock_analysis:
                mock_analysis.return_value = {
                    'refined_label': 'test_object',
                    'confidence': 80
                }
                
                import time
                start_time = time.time()
                
                analyzer.analyze_objects_with_spatial_context(
                    test_image, objects, {}, mock_vision_client
                )
                
                processing_time = time.time() - start_time
                
                # Performance assertions (adjust thresholds as needed)
                objects_per_second = count / max(processing_time, 0.001)
                
                # Should process at least 1 object per second (very conservative)
                assert objects_per_second >= 0.5, f"Processing too slow: {objects_per_second:.2f} obj/sec for {count} objects"
    
    def test_memory_usage_stability(self, mock_config, mock_vision_client, test_image):
        """Test memory usage doesn't grow excessively"""
        import psutil
        import os
        
        spatial_config = SpatialContextConfig(enable_caching=False)  # Disable caching
        analyzer = SpatialContextAnalyzer(mock_config, spatial_config)
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Process multiple batches
        for batch in range(5):
            objects = [
                MockObject(i, [i*30, i*30, (i+1)*30, (i+1)*30], f"batch_{batch}_obj_{i}", 0.8)
                for i in range(10)
            ]
            
            with patch.object(analyzer, '_run_contextual_analysis') as mock_analysis:
                mock_analysis.return_value = {
                    'refined_label': f'batch_{batch}_object',
                    'confidence': 75
                }
                
                analyzer.analyze_objects_with_spatial_context(
                    test_image, objects, {}, mock_vision_client
                )
        
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_growth = final_memory - initial_memory
        
        # Memory growth should be reasonable (less than 100MB for this test)
        assert memory_growth < 100, f"Excessive memory growth: {memory_growth:.1f}MB"


if __name__ == "__main__":
    # Run tests if executed directly
    pytest.main([__file__, "-v", "--tb=short"])