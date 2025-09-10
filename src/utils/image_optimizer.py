"""
Image optimization utilities for Vision API processing.
Reduces image size and file size to prevent API timeouts.
"""

import base64
import io
import logging
from typing import Tuple, Optional
import numpy as np
from PIL import Image, ImageOps
import cv2

logger = logging.getLogger(__name__)


class ImageOptimizer:
    """Optimizes images for Vision API processing"""
    
    def __init__(self, max_dimension: int = 1024, jpeg_quality: int = 85):
        """
        Initialize image optimizer
        
        Args:
            max_dimension: Maximum width or height in pixels
            jpeg_quality: JPEG compression quality (1-100)
        """
        self.max_dimension = max_dimension
        self.jpeg_quality = jpeg_quality
    
    def optimize_for_vision_api(self, image: np.ndarray) -> str:
        """
        Optimize image for Vision API by resizing and compressing
        
        Args:
            image: Image as numpy array (RGB format)
            
        Returns:
            Base64 encoded optimized image
        """
        try:
            # Convert to PIL Image
            pil_image = Image.fromarray(image)
            
            # Resize image while maintaining aspect ratio
            optimized_image = self._resize_image(pil_image)
            
            # Convert to base64 with JPEG compression
            base64_image = self._encode_as_base64_jpeg(optimized_image)
            
            # Log optimization results
            original_size = self._estimate_size(pil_image)
            optimized_size = len(base64_image)
            compression_ratio = original_size / optimized_size if optimized_size > 0 else 1
            
            logger.info(f"Image optimized: {original_size:,} → {optimized_size:,} bytes "
                       f"({compression_ratio:.1f}x compression)")
            
            return base64_image
            
        except Exception as e:
            logger.error(f"Image optimization failed: {e}")
            # Fallback to simple conversion
            return self._fallback_encode(image)
    
    def optimize_cropped_object(self, cropped_image: np.ndarray, 
                               min_size: int = 50, max_size: int = 512) -> str:
        """
        Optimize cropped object images with appropriate sizing
        
        Args:
            cropped_image: Cropped object as numpy array
            min_size: Minimum dimension to upscale to
            max_size: Maximum dimension to downscale to
            
        Returns:
            Base64 encoded optimized image
        """
        try:
            pil_image = Image.fromarray(cropped_image)
            
            # Get current dimensions
            width, height = pil_image.size
            max_current = max(width, height)
            
            # Determine target size
            if max_current < min_size:
                # Upscale small objects for better visibility
                scale_factor = min_size / max_current
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            elif max_current > max_size:
                # Downscale large objects to save bandwidth
                scale_factor = max_size / max_current
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                pil_image = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Apply sharpening for small objects (if available)
            if max(pil_image.size) <= 200:
                try:
                    # Try to use unsharp_mask if available (newer PIL versions)
                    pil_image = ImageOps.unsharp_mask(pil_image, radius=1, percent=150, threshold=3)
                except AttributeError:
                    # Fallback for older PIL versions - skip sharpening
                    pass
            
            return self._encode_as_base64_jpeg(pil_image)
            
        except Exception as e:
            logger.error(f"Object optimization failed: {e}")
            return self._fallback_encode(cropped_image)
    
    def create_optimized_grid(self, object_images: list, grid_size: Tuple[int, int] = None) -> str:
        """
        Create an optimized grid of object images
        
        Args:
            object_images: List of numpy arrays (cropped objects)
            grid_size: Optional (cols, rows) for grid layout
            
        Returns:
            Base64 encoded grid image
        """
        try:
            if not object_images:
                return ""
            
            # Determine grid layout
            num_objects = len(object_images)
            if grid_size is None:
                cols = int(np.ceil(np.sqrt(num_objects)))
                rows = int(np.ceil(num_objects / cols))
            else:
                cols, rows = grid_size
            
            # Determine cell size (ensure objects are visible)
            cell_size = min(200, self.max_dimension // max(cols, rows))
            if cell_size < 100:
                cell_size = 100
            
            # Create grid canvas
            grid_width = cols * cell_size
            grid_height = rows * cell_size
            grid_image = Image.new('RGB', (grid_width, grid_height), (240, 240, 240))
            
            # Place objects in grid
            for i, obj_img in enumerate(object_images):
                if i >= cols * rows:
                    break
                
                row = i // cols
                col = i % cols
                
                # Resize object to fit cell
                pil_obj = Image.fromarray(obj_img)
                pil_obj.thumbnail((cell_size - 10, cell_size - 10), Image.Resampling.LANCZOS)
                
                # Center object in cell
                x_offset = col * cell_size + (cell_size - pil_obj.width) // 2
                y_offset = row * cell_size + (cell_size - pil_obj.height) // 2
                
                grid_image.paste(pil_obj, (x_offset, y_offset))
            
            return self._encode_as_base64_jpeg(grid_image)
            
        except Exception as e:
            logger.error(f"Grid creation failed: {e}")
            return ""
    
    def _resize_image(self, pil_image: Image.Image) -> Image.Image:
        """Resize image while maintaining aspect ratio"""
        width, height = pil_image.size
        max_current = max(width, height)
        
        if max_current <= self.max_dimension:
            return pil_image
        
        # Calculate new dimensions
        scale_factor = self.max_dimension / max_current
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        
        # Resize with high-quality resampling
        resized = pil_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        logger.debug(f"Resized image: {width}x{height} → {new_width}x{new_height}")
        
        return resized
    
    def _encode_as_base64_jpeg(self, pil_image: Image.Image) -> str:
        """Encode PIL image as base64 JPEG with compression"""
        buffer = io.BytesIO()
        
        # Convert to RGB if necessary
        if pil_image.mode in ('RGBA', 'LA'):
            # Create white background for transparent images
            background = Image.new('RGB', pil_image.size, (255, 255, 255))
            if pil_image.mode == 'RGBA':
                background.paste(pil_image, mask=pil_image.split()[-1])
            else:
                background.paste(pil_image)
            pil_image = background
        elif pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Save with JPEG compression
        pil_image.save(buffer, format='JPEG', quality=self.jpeg_quality, optimize=True)
        
        return base64.b64encode(buffer.getvalue()).decode()
    
    def _estimate_size(self, pil_image: Image.Image) -> int:
        """Estimate uncompressed image size in bytes"""
        width, height = pil_image.size
        channels = len(pil_image.getbands())
        return width * height * channels
    
    def _fallback_encode(self, image: np.ndarray) -> str:
        """Fallback encoding method"""
        try:
            pil_image = Image.fromarray(image)
            return self._encode_as_base64_jpeg(pil_image)
        except Exception as e:
            logger.error(f"Fallback encoding failed: {e}")
            return ""


# Global optimizer instance
image_optimizer = ImageOptimizer()


def optimize_image_for_vision(image: np.ndarray) -> str:
    """Convenience function for image optimization"""
    return image_optimizer.optimize_for_vision_api(image)


def optimize_cropped_object(cropped_image: np.ndarray) -> str:
    """Convenience function for object optimization"""
    return image_optimizer.optimize_cropped_object(cropped_image)


def create_object_grid(object_images: list) -> str:
    """Convenience function for grid creation"""
    return image_optimizer.create_optimized_grid(object_images)


def create_optimized_grid(object_images: list) -> str:
    """Alternative convenience function name for backward compatibility"""
    return image_optimizer.create_optimized_grid(object_images)