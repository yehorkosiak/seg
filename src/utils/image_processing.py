"""
Image processing utilities for YOLOE integration.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from typing import Union, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Utility class for image processing operations."""
    
    @staticmethod
    def load_image(
        image_path: Union[str, np.ndarray, Image.Image],
        target_size: Optional[Tuple[int, int]] = None,
        maintain_aspect_ratio: bool = True
    ) -> np.ndarray:
        """
        Load and preprocess an image.
        
        Args:
            image_path: Path to image, numpy array, or PIL Image
            target_size: Target size (width, height)
            maintain_aspect_ratio: Whether to maintain aspect ratio when resizing
            
        Returns:
            Processed image as numpy array (BGR format)
        """
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image from {image_path}")
        elif isinstance(image_path, np.ndarray):
            image = image_path.copy()
        elif isinstance(image_path, Image.Image):
            image = cv2.cvtColor(np.array(image_path), cv2.COLOR_RGB2BGR)
        else:
            raise ValueError("Unsupported image type")
        
        # Resize if target size specified
        if target_size is not None:
            if maintain_aspect_ratio:
                image = ImageProcessor.resize_maintain_aspect_ratio(image, target_size)
            else:
                image = cv2.resize(image, target_size)
        
        return image
    
    @staticmethod
    def resize_maintain_aspect_ratio(
        image: np.ndarray, 
        target_size: Tuple[int, int],
        fill_color: Tuple[int, int, int] = (114, 114, 114)
    ) -> np.ndarray:
        """
        Resize image maintaining aspect ratio with padding.
        
        Args:
            image: Input image
            target_size: Target size (width, height)
            fill_color: Color for padding (BGR format)
            
        Returns:
            Resized image with padding
        """
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        
        # Calculate new dimensions
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h))
        
        # Create padded image
        padded = np.full((target_h, target_w, 3), fill_color, dtype=np.uint8)
        
        # Calculate padding offsets
        y_offset = (target_h - new_h) // 2
        x_offset = (target_w - new_w) // 2
        
        # Place resized image in center
        padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        
        return padded
    
    @staticmethod
    def normalize_image(image: np.ndarray, mean: Tuple[float, ...] = (0.485, 0.456, 0.406), 
                       std: Tuple[float, ...] = (0.229, 0.224, 0.225)) -> np.ndarray:
        """
        Normalize image using ImageNet statistics or custom values.
        
        Args:
            image: Input image (0-255 range)
            mean: Mean values for normalization
            std: Standard deviation values for normalization
            
        Returns:
            Normalized image
        """
        # Convert to float and normalize to 0-1
        image = image.astype(np.float32) / 255.0
        
        # Apply normalization
        for i in range(3):
            image[:, :, i] = (image[:, :, i] - mean[i]) / std[i]
        
        return image
    
    @staticmethod
    def enhance_image(image: np.ndarray, brightness: float = 1.0, 
                     contrast: float = 1.0, saturation: float = 1.0) -> np.ndarray:
        """
        Enhance image brightness, contrast, and saturation.
        
        Args:
            image: Input image
            brightness: Brightness factor (1.0 = no change)
            contrast: Contrast factor (1.0 = no change)  
            saturation: Saturation factor (1.0 = no change)
            
        Returns:
            Enhanced image
        """
        # Convert to PIL for enhancement
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        # Apply enhancements
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(pil_image)
            pil_image = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(pil_image)
            pil_image = enhancer.enhance(contrast)
            
        if saturation != 1.0:
            enhancer = ImageEnhance.Color(pil_image)
            pil_image = enhancer.enhance(saturation)
        
        # Convert back to numpy array
        enhanced = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        
        return enhanced
    
    @staticmethod
    def create_mosaic(images: list, grid_size: Tuple[int, int] = None) -> np.ndarray:
        """
        Create a mosaic from multiple images.
        
        Args:
            images: List of images (numpy arrays)
            grid_size: Grid size (rows, cols). If None, auto-calculate
            
        Returns:
            Mosaic image
        """
        if not images:
            raise ValueError("No images provided")
        
        num_images = len(images)
        
        # Auto-calculate grid size if not provided
        if grid_size is None:
            cols = int(np.ceil(np.sqrt(num_images)))
            rows = int(np.ceil(num_images / cols))
            grid_size = (rows, cols)
        
        rows, cols = grid_size
        
        # Get dimensions of first image
        h, w = images[0].shape[:2]
        
        # Create mosaic
        mosaic = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        
        for i, image in enumerate(images):
            if i >= rows * cols:
                break
                
            row = i // cols
            col = i % cols
            
            # Resize image to match first image dimensions
            if image.shape[:2] != (h, w):
                image = cv2.resize(image, (w, h))
            
            # Place image in mosaic
            y1, y2 = row * h, (row + 1) * h
            x1, x2 = col * w, (col + 1) * w
            mosaic[y1:y2, x1:x2] = image
        
        return mosaic
    
    @staticmethod
    def apply_gaussian_blur(image: np.ndarray, kernel_size: int = 5, 
                          sigma: float = 0) -> np.ndarray:
        """
        Apply Gaussian blur to image.
        
        Args:
            image: Input image
            kernel_size: Blur kernel size (must be odd)
            sigma: Gaussian sigma (0 = auto-calculate)
            
        Returns:
            Blurred image
        """
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    
    @staticmethod
    def convert_color_space(image: np.ndarray, conversion: str) -> np.ndarray:
        """
        Convert image color space.
        
        Args:
            image: Input image
            conversion: Color space conversion (e.g., 'BGR2RGB', 'BGR2HSV')
            
        Returns:
            Converted image
        """
        conversion_map = {
            'BGR2RGB': cv2.COLOR_BGR2RGB,
            'RGB2BGR': cv2.COLOR_RGB2BGR,
            'BGR2HSV': cv2.COLOR_BGR2HSV,
            'HSV2BGR': cv2.COLOR_HSV2BGR,
            'BGR2GRAY': cv2.COLOR_BGR2GRAY,
            'GRAY2BGR': cv2.COLOR_GRAY2BGR,
            'BGR2LAB': cv2.COLOR_BGR2LAB,
            'LAB2BGR': cv2.COLOR_LAB2BGR
        }
        
        if conversion not in conversion_map:
            available = ', '.join(conversion_map.keys())
            raise ValueError(f"Unsupported conversion: {conversion}. Available: {available}")
        
        return cv2.cvtColor(image, conversion_map[conversion])
    
    @staticmethod
    def save_image(image: np.ndarray, output_path: str, quality: int = 95) -> bool:
        """
        Save image to file.
        
        Args:
            image: Image to save
            output_path: Output file path
            quality: JPEG quality (for JPEG files)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Set compression parameters based on file extension
            ext = output_path.lower().split('.')[-1]
            
            if ext in ['jpg', 'jpeg']:
                params = [cv2.IMWRITE_JPEG_QUALITY, quality]
            elif ext == 'png':
                params = [cv2.IMWRITE_PNG_COMPRESSION, 9 - (quality // 10)]
            else:
                params = []
            
            return cv2.imwrite(output_path, image, params)
        except Exception as e:
            logger.error(f"Failed to save image: {e}")
            return False