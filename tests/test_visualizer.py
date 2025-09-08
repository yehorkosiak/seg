"""
Unit tests for visualization functionality.
"""

import unittest
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import tempfile
import cv2

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.visualizer import Visualizer
from src.utils.drawing import DrawingUtils
from src.utils.image_processing import ImageProcessor


class TestVisualizer(unittest.TestCase):
    """Test cases for Visualizer class."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures."""
        # Create test image
        cls.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cls.test_image[100:200, 100:200] = [255, 0, 0]  # Red square
        cls.test_image[300:400, 300:400] = [0, 255, 0]  # Green square
        
        # Create mock detection results
        cls.mock_detection_results = {
            'detections': [
                {
                    'bbox': [100, 100, 200, 200],
                    'confidence': 0.85,
                    'class_name': 'person',
                    'class_id': 0,
                    'mask': np.ones((480, 640), dtype=np.uint8) * 255
                },
                {
                    'bbox': [300, 300, 400, 400],
                    'confidence': 0.75,
                    'class_name': 'car',
                    'class_id': 1,
                    'mask': np.ones((480, 640), dtype=np.uint8) * 128
                }
            ],
            'image_size': (640, 480),
            'model_info': {
                'model': 'yoloe-v8-s',
                'confidence_threshold': 0.3,
                'iou_threshold': 0.5
            }
        }
        
        # Set up temp directory
        cls.temp_dir = Path(tempfile.mkdtemp())
        
    def setUp(self):
        """Set up for each test."""
        self.visualizer = Visualizer()
        
    def test_visualizer_initialization(self):
        """Test visualizer initialization with different parameters."""
        # Test default initialization
        vis1 = Visualizer()
        self.assertEqual(vis1.font_scale, 0.6)
        self.assertEqual(vis1.thickness, 2)
        self.assertEqual(vis1.mask_alpha, 0.5)
        
        # Test custom initialization
        vis2 = Visualizer(
            font_scale=0.8,
            thickness=3,
            mask_alpha=0.7,
            show_masks=False
        )
        self.assertEqual(vis2.font_scale, 0.8)
        self.assertEqual(vis2.thickness, 3)
        self.assertEqual(vis2.mask_alpha, 0.7)
        self.assertFalse(vis2.show_masks)
        
    def test_detection_visualization(self):
        """Test basic detection visualization."""
        result_image = self.visualizer.visualize_detections(
            self.test_image,
            self.mock_detection_results,
            include_legend=False,
            include_info_panel=False
        )
        
        # Check that result is numpy array with correct shape
        self.assertIsInstance(result_image, np.ndarray)
        self.assertEqual(len(result_image.shape), 3)
        self.assertEqual(result_image.shape[2], 3)
        
        # Check that image has been modified (not identical to original)
        self.assertFalse(np.array_equal(result_image[:self.test_image.shape[0]], self.test_image))
        
    def test_legend_creation(self):
        """Test legend creation."""
        legend = self.visualizer.drawing_utils.create_legend(
            self.mock_detection_results['detections']
        )
        
        # Check legend properties
        self.assertIsInstance(legend, np.ndarray)
        self.assertEqual(len(legend.shape), 3)
        self.assertEqual(legend.shape[2], 3)
        self.assertGreater(legend.shape[0], 0)  # Height > 0
        self.assertGreater(legend.shape[1], 0)  # Width > 0
        
    def test_histogram_creation(self):
        """Test confidence histogram creation."""
        histogram = self.visualizer.drawing_utils.create_confidence_histogram(
            self.mock_detection_results['detections']
        )
        
        # Check histogram properties
        self.assertIsInstance(histogram, np.ndarray)
        self.assertEqual(len(histogram.shape), 3)
        self.assertEqual(histogram.shape[2], 3)
        
    def test_detection_summary(self):
        """Test detection summary creation."""
        summary = self.visualizer.create_detection_summary(
            self.mock_detection_results
        )
        
        # Check summary properties
        self.assertIsInstance(summary, np.ndarray)
        self.assertEqual(len(summary.shape), 3)
        self.assertEqual(summary.shape[2], 3)
        
    def test_comparison_grid(self):
        """Test comparison grid creation."""
        # Create multiple image-result pairs
        images_and_results = [
            (self.test_image.copy(), self.mock_detection_results),
            (self.test_image.copy(), self.mock_detection_results)
        ]
        
        grid = self.visualizer.create_comparison_grid(
            images_and_results,
            grid_cols=2,
            target_size=(200, 150)
        )
        
        # Check grid properties
        self.assertIsInstance(grid, np.ndarray)
        self.assertEqual(len(grid.shape), 3)
        self.assertEqual(grid.shape[2], 3)
        
        # Grid should be wider than individual images due to multiple columns
        self.assertGreaterEqual(grid.shape[1], 400)  # At least 2 * 200
        
    def test_style_modification(self):
        """Test visualization style modification."""
        original_font_scale = self.visualizer.font_scale
        original_thickness = self.visualizer.thickness
        original_mask_alpha = self.visualizer.mask_alpha
        
        # Modify style
        self.visualizer.set_style(
            font_scale=0.8,
            thickness=3,
            mask_alpha=0.7
        )
        
        # Check changes
        self.assertNotEqual(self.visualizer.font_scale, original_font_scale)
        self.assertNotEqual(self.visualizer.thickness, original_thickness)
        self.assertNotEqual(self.visualizer.mask_alpha, original_mask_alpha)
        
        self.assertEqual(self.visualizer.font_scale, 0.8)
        self.assertEqual(self.visualizer.thickness, 3)
        self.assertEqual(self.visualizer.mask_alpha, 0.7)
        
    def test_empty_detections(self):
        """Test visualization with no detections."""
        empty_results = {
            'detections': [],
            'image_size': (640, 480),
            'model_info': {'model': 'test'}
        }
        
        result_image = self.visualizer.visualize_detections(
            self.test_image,
            empty_results,
            include_legend=True,
            include_info_panel=True
        )
        
        # Should not crash and should return valid image
        self.assertIsInstance(result_image, np.ndarray)
        self.assertEqual(len(result_image.shape), 3)
        
    def test_save_visualization(self):
        """Test saving visualization to file."""
        output_path = self.temp_dir / "test_visualization.jpg"
        
        result_image = self.visualizer.visualize_detections(
            self.test_image,
            self.mock_detection_results,
            output_path=output_path
        )
        
        # Check file was created
        self.assertTrue(output_path.exists())
        
        # Check file can be read back
        loaded_image = cv2.imread(str(output_path))
        self.assertIsNotNone(loaded_image)
        self.assertEqual(loaded_image.shape, result_image.shape)
        
    @classmethod
    def tearDownClass(cls):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(cls.temp_dir)


class TestDrawingUtils(unittest.TestCase):
    """Test cases for DrawingUtils class."""
    
    def setUp(self):
        """Set up for each test."""
        self.drawing_utils = DrawingUtils()
        self.test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
    def test_color_consistency(self):
        """Test that colors are consistent for same class."""
        color1 = self.drawing_utils.get_color("person", 0)
        color2 = self.drawing_utils.get_color("person", 0)
        
        self.assertEqual(color1, color2)
        
        # Different classes should have different colors
        color3 = self.drawing_utils.get_color("car", 1)
        self.assertNotEqual(color1, color3)
        
    def test_bounding_box_drawing(self):
        """Test bounding box drawing."""
        original_image = self.test_image.copy()
        
        result = self.drawing_utils.draw_bounding_box(
            self.test_image,
            [100, 100, 200, 200],
            "person",
            0.85,
            0
        )
        
        # Image should be modified
        self.assertFalse(np.array_equal(result, original_image))
        
        # Should return same image object (modified in place)
        self.assertIs(result, self.test_image)
        
    def test_mask_drawing(self):
        """Test segmentation mask drawing."""
        original_image = self.test_image.copy()
        mask = np.zeros((480, 640), dtype=np.uint8)
        mask[100:200, 100:200] = 255  # White square in mask
        
        result = self.drawing_utils.draw_segmentation_mask(
            self.test_image,
            mask,
            "person",
            0,
            alpha=0.5
        )
        
        # Image should be modified
        self.assertFalse(np.array_equal(result, original_image))
        
    def test_image_combination(self):
        """Test horizontal image combination."""
        img1 = np.zeros((100, 150, 3), dtype=np.uint8)
        img2 = np.ones((100, 200, 3), dtype=np.uint8) * 255
        
        combined = self.drawing_utils.combine_images_horizontal([img1, img2])
        
        # Check combined dimensions
        self.assertEqual(combined.shape[0], 100)  # Height should match
        self.assertEqual(combined.shape[1], 350)  # Width should be sum
        self.assertEqual(combined.shape[2], 3)    # Channels should be 3


class TestImageProcessor(unittest.TestCase):
    """Test cases for ImageProcessor class."""
    
    def setUp(self):
        """Set up for each test."""
        self.processor = ImageProcessor()
        self.test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
    def test_image_loading(self):
        """Test image loading from different sources."""
        # Test numpy array
        result = self.processor.load_image(self.test_image)
        self.assertIsInstance(result, np.ndarray)
        
        # Test PIL Image
        pil_image = Image.fromarray(self.test_image)
        result = self.processor.load_image(pil_image)
        self.assertIsInstance(result, np.ndarray)
        
    def test_resize_maintain_aspect_ratio(self):
        """Test aspect ratio preserving resize."""
        resized = self.processor.resize_maintain_aspect_ratio(
            self.test_image,
            (800, 600)
        )
        
        # Check output dimensions
        self.assertEqual(resized.shape[:2], (600, 800))
        
    def test_image_enhancement(self):
        """Test image enhancement."""
        enhanced = self.processor.enhance_image(
            self.test_image,
            brightness=1.2,
            contrast=1.1,
            saturation=0.9
        )
        
        self.assertIsInstance(enhanced, np.ndarray)
        self.assertEqual(enhanced.shape, self.test_image.shape)
        
    def test_color_space_conversion(self):
        """Test color space conversion."""
        # Test BGR to RGB conversion
        rgb_image = self.processor.convert_color_space(
            self.test_image, 'BGR2RGB'
        )
        
        self.assertEqual(rgb_image.shape, self.test_image.shape)
        
        # Test invalid conversion
        with self.assertRaises(ValueError):
            self.processor.convert_color_space(
                self.test_image, 'INVALID_CONVERSION'
            )


if __name__ == '__main__':
    unittest.main()