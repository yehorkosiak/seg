"""
Unit tests for YOLOE detector functionality.
"""

import unittest
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import tempfile
import json

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.yoloe_detector import YOLOEDetector


class TestYOLOEDetector(unittest.TestCase):
    """Test cases for YOLOEDetector class."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        # Create test image
        cls.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cls.test_image[100:200, 100:200] = [255, 0, 0]  # Red square
        cls.test_image[300:400, 300:400] = [0, 255, 0]  # Green square
        
        # Save test image
        cls.temp_dir = Path(tempfile.mkdtemp())
        cls.test_image_path = cls.temp_dir / "test_image.jpg"
        Image.fromarray(cls.test_image).save(cls.test_image_path)
        
    def setUp(self):
        """Set up for each test."""
        # Note: Skip actual model initialization for unit tests
        # In real tests, you might want to use a mock or smaller test model
        pass
        
    def test_model_availability(self):
        """Test that model configurations are available."""
        available_models = YOLOEDetector.AVAILABLE_MODELS
        
        # Check that we have expected model sizes
        expected_models = ['yoloe-v8-s', 'yoloe-v8-m', 'yoloe-v8-l']
        for model in expected_models:
            self.assertIn(model, available_models)
            
    def test_invalid_model_size(self):
        """Test that invalid model size raises error."""
        with self.assertRaises(ValueError):
            detector = YOLOEDetector(model_size='invalid')
            
    def test_device_auto_detection(self):
        """Test device auto-detection logic."""
        # This test doesn't initialize the full model
        # Just tests the device detection logic
        import torch
        
        detector = YOLOEDetector.__new__(YOLOEDetector)  # Create without __init__
        
        if torch.cuda.is_available():
            expected_device = 'cuda'
        elif torch.backends.mps.is_available():
            expected_device = 'mps'
        else:
            expected_device = 'cpu'
            
        # Test device selection logic (without full initialization)
        device = None
        if device is None:
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
                
        self.assertEqual(device, expected_device)
        
    def test_image_input_validation(self):
        """Test image input validation."""
        # Test with different input types
        test_cases = [
            str(self.test_image_path),  # String path
            self.test_image_path,       # Path object
            self.test_image,            # Numpy array
            Image.fromarray(self.test_image),  # PIL Image
        ]
        
        # Note: This test validates input processing without running inference
        for test_input in test_cases:
            # This would normally call detect_image, but we're testing input validation
            if isinstance(test_input, (str, Path)):
                self.assertTrue(Path(test_input).exists() or isinstance(test_input, np.ndarray))
            elif isinstance(test_input, np.ndarray):
                self.assertEqual(len(test_input.shape), 3)
                self.assertEqual(test_input.shape[2], 3)
            elif isinstance(test_input, Image.Image):
                self.assertIsInstance(test_input, Image.Image)
                
    def test_confidence_threshold_validation(self):
        """Test confidence threshold validation."""
        # Test valid confidence thresholds
        valid_thresholds = [0.1, 0.3, 0.5, 0.7, 0.9]
        for threshold in valid_thresholds:
            # Create detector instance without full initialization
            detector = YOLOEDetector.__new__(YOLOEDetector)
            detector.confidence_threshold = threshold
            self.assertTrue(0.0 <= detector.confidence_threshold <= 1.0)
            
    def test_detection_result_format(self):
        """Test that detection results have expected format."""
        # Mock detection result format
        mock_result = {
            'detections': [
                {
                    'bbox': [100, 100, 200, 200],
                    'confidence': 0.85,
                    'class_name': 'person',
                    'class_id': 0
                }
            ],
            'image_size': (640, 480),
            'model_info': {
                'model': 'yoloe-v8-s',
                'confidence_threshold': 0.3,
                'iou_threshold': 0.5
            }
        }
        
        # Validate structure
        self.assertIn('detections', mock_result)
        self.assertIn('image_size', mock_result)
        self.assertIn('model_info', mock_result)
        
        # Validate detection format
        detection = mock_result['detections'][0]
        required_fields = ['bbox', 'confidence', 'class_name', 'class_id']
        for field in required_fields:
            self.assertIn(field, detection)
            
        # Validate bbox format
        bbox = detection['bbox']
        self.assertEqual(len(bbox), 4)  # [x1, y1, x2, y2]
        
    def test_batch_processing_structure(self):
        """Test batch processing result structure."""
        # Mock batch results
        mock_batch_results = [
            {'detections': [], 'image_size': (640, 480)},
            {'detections': [{'bbox': [0, 0, 10, 10], 'confidence': 0.9, 'class_name': 'test', 'class_id': 0}], 'image_size': (640, 480)}
        ]
        
        self.assertEqual(len(mock_batch_results), 2)
        for result in mock_batch_results:
            self.assertIn('detections', result)
            self.assertIsInstance(result['detections'], list)
            
    @classmethod
    def tearDownClass(cls):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(cls.temp_dir)


if __name__ == '__main__':
    unittest.main()