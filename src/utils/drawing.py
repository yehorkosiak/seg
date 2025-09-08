"""
Drawing utilities for visualization of detection results.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import List, Dict, Tuple, Optional, Union
import random
import logging

logger = logging.getLogger(__name__)


class DrawingUtils:
    """Utility class for drawing detection results on images."""
    
    # Predefined colors for different classes (BGR format)
    COLORS = [
        (255, 0, 0),    # Red
        (0, 255, 0),    # Green  
        (0, 0, 255),    # Blue
        (255, 255, 0),  # Cyan
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (128, 0, 128),  # Purple
        (255, 165, 0),  # Orange
        (0, 128, 0),    # Dark Green
        (128, 128, 0),  # Olive
        (0, 128, 128),  # Teal
        (128, 0, 0),    # Maroon
        (0, 0, 128),    # Navy
        (255, 192, 203), # Pink
        (165, 42, 42),  # Brown
        (128, 128, 128) # Gray
    ]
    
    def __init__(self, font_scale: float = 0.6, thickness: int = 2):
        """
        Initialize drawing utilities.
        
        Args:
            font_scale: Font scale for text
            thickness: Line thickness for drawing
        """
        self.font_scale = font_scale
        self.thickness = thickness
        self.color_map = {}
        
    def get_color(self, class_name: str, class_id: int = None) -> Tuple[int, int, int]:
        """
        Get consistent color for a class.
        
        Args:
            class_name: Name of the class
            class_id: ID of the class
            
        Returns:
            Color tuple (B, G, R)
        """
        if class_name not in self.color_map:
            if class_id is not None and class_id < len(self.COLORS):
                self.color_map[class_name] = self.COLORS[class_id]
            else:
                # Generate random color if no predefined color available
                random.seed(hash(class_name) % 2147483647)  # Consistent random color
                color = (
                    random.randint(0, 255),
                    random.randint(0, 255),
                    random.randint(0, 255)
                )
                self.color_map[class_name] = color
        
        return self.color_map[class_name]
    
    def draw_bounding_box(
        self,
        image: np.ndarray,
        bbox: List[float],
        class_name: str,
        confidence: float,
        class_id: int = None,
        color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        Draw bounding box with label on image.
        
        Args:
            image: Input image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            class_name: Class name
            confidence: Detection confidence
            class_id: Class ID
            color: Custom color (BGR format)
            
        Returns:
            Image with bounding box drawn
        """
        if color is None:
            color = self.get_color(class_name, class_id)
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), color, self.thickness)
        
        # Prepare label text
        label = f"{class_name}: {confidence:.2f}"
        
        # Calculate text size and position
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1
        )
        
        # Draw label background
        label_y = max(y1, text_height + 10)
        cv2.rectangle(
            image,
            (x1, label_y - text_height - 10),
            (x1 + text_width, label_y + baseline - 5),
            color,
            -1
        )
        
        # Draw label text
        text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
        cv2.putText(
            image,
            label,
            (x1, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            self.font_scale,
            text_color,
            1
        )
        
        return image
    
    def draw_segmentation_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        class_name: str,
        class_id: int = None,
        alpha: float = 0.5,
        color: Optional[Tuple[int, int, int]] = None
    ) -> np.ndarray:
        """
        Draw segmentation mask overlay on image.
        
        Args:
            image: Input image
            mask: Segmentation mask (binary or probability map)
            class_name: Class name
            class_id: Class ID
            alpha: Transparency factor
            color: Custom color (BGR format)
            
        Returns:
            Image with mask overlay
        """
        if color is None:
            color = self.get_color(class_name, class_id)
        
        # Ensure mask is binary
        if mask.max() > 1:
            mask = mask.astype(np.float32) / 255.0
        
        # Resize mask to match image if needed
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]))
        
        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[:, :] = color
        
        # Apply mask
        if len(mask.shape) == 2:
            mask = mask[:, :, np.newaxis]
        
        # Blend with original image
        masked_image = image.copy()
        
        # Handle mask dimensions properly
        if len(mask.shape) == 3:
            mask = mask.squeeze()
        
        # Ensure mask is binary and normalize if needed
        if mask.max() > 1.0:
            mask = mask / 255.0
        
        # Apply mask only where mask > threshold
        mask_threshold = 0.5
        mask_binary = (mask > mask_threshold).astype(np.float32)
        
        # Apply colored mask only to masked regions
        for i in range(3):
            channel_overlay = colored_mask[:, :, i] * mask_binary
            masked_image[:, :, i] = (
                masked_image[:, :, i] * (1 - alpha * mask_binary) + 
                channel_overlay * alpha
            ).astype(np.uint8)
        
        return masked_image
    
    def draw_all_detections(
        self,
        image: np.ndarray,
        detections: List[Dict],
        show_masks: bool = True,
        show_boxes: bool = True,
        mask_alpha: float = 0.5
    ) -> np.ndarray:
        """
        Draw all detections on image.
        
        Args:
            image: Input image
            detections: List of detection dictionaries
            show_masks: Whether to show segmentation masks
            show_boxes: Whether to show bounding boxes
            mask_alpha: Transparency for masks
            
        Returns:
            Image with all detections drawn
        """
        result_image = image.copy()
        
        for detection in detections:
            # Draw segmentation mask if available
            if show_masks and 'mask' in detection:
                result_image = self.draw_segmentation_mask(
                    result_image,
                    detection['mask'],
                    detection['class_name'],
                    detection.get('class_id'),
                    alpha=mask_alpha
                )
            
            # Draw bounding box
            if show_boxes:
                result_image = self.draw_bounding_box(
                    result_image,
                    detection['bbox'],
                    detection['class_name'],
                    detection['confidence'],
                    detection.get('class_id')
                )
        
        return result_image
    
    def create_legend(
        self,
        detections: List[Dict],
        legend_width: int = 300,
        legend_height: Optional[int] = None
    ) -> np.ndarray:
        """
        Create a legend showing detected classes and their colors.
        
        Args:
            detections: List of detection dictionaries
            legend_width: Width of legend image
            legend_height: Height of legend image (auto if None)
            
        Returns:
            Legend image
        """
        # Get unique classes
        unique_classes = {}
        for detection in detections:
            class_name = detection['class_name']
            if class_name not in unique_classes:
                unique_classes[class_name] = {
                    'color': self.get_color(class_name, detection.get('class_id')),
                    'count': 0
                }
            unique_classes[class_name]['count'] += 1
        
        if not unique_classes:
            return np.zeros((50, legend_width, 3), dtype=np.uint8)
        
        # Calculate legend height
        if legend_height is None:
            legend_height = max(200, len(unique_classes) * 40 + 40)
        
        # Create legend image
        legend = np.ones((legend_height, legend_width, 3), dtype=np.uint8) * 240
        
        # Draw title
        cv2.putText(
            legend, "Detected Objects", (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
        )
        
        # Draw class entries
        y_offset = 60
        for class_name, info in unique_classes.items():
            color = info['color']
            count = info['count']
            
            # Draw color rectangle
            cv2.rectangle(legend, (10, y_offset - 15), (30, y_offset + 5), color, -1)
            cv2.rectangle(legend, (10, y_offset - 15), (30, y_offset + 5), (0, 0, 0), 1)
            
            # Draw class name and count
            text = f"{class_name} ({count})"
            cv2.putText(
                legend, text, (40, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )
            
            y_offset += 30
        
        return legend
    
    def create_confidence_histogram(
        self,
        detections: List[Dict],
        hist_width: int = 400,
        hist_height: int = 200
    ) -> np.ndarray:
        """
        Create confidence score histogram.
        
        Args:
            detections: List of detection dictionaries
            hist_width: Width of histogram image
            hist_height: Height of histogram image
            
        Returns:
            Histogram image
        """
        if not detections:
            return np.zeros((hist_height, hist_width, 3), dtype=np.uint8)
        
        # Extract confidence scores
        confidences = [det['confidence'] for det in detections]
        
        # Create histogram
        hist, bins = np.histogram(confidences, bins=10, range=(0, 1))
        
        # Create image
        hist_image = np.ones((hist_height, hist_width, 3), dtype=np.uint8) * 240
        
        # Draw histogram bars
        max_count = max(hist) if max(hist) > 0 else 1
        bar_width = hist_width // len(hist)
        
        for i, count in enumerate(hist):
            if count > 0:
                bar_height = int((count / max_count) * (hist_height - 40))
                x1 = i * bar_width + 10
                x2 = (i + 1) * bar_width - 10
                y1 = hist_height - 20
                y2 = hist_height - 20 - bar_height
                
                cv2.rectangle(hist_image, (x1, y1), (x2, y2), (100, 150, 100), -1)
                cv2.rectangle(hist_image, (x1, y1), (x2, y2), (0, 0, 0), 1)
                
                # Add bin label
                bin_center = (bins[i] + bins[i + 1]) / 2
                cv2.putText(
                    hist_image, f"{bin_center:.1f}",
                    (x1, hist_height - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1
                )
        
        # Add title
        cv2.putText(
            hist_image, "Confidence Distribution",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
        
        return hist_image
    
    def combine_images_horizontal(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Combine multiple images horizontally with safe scaling.
        
        Args:
            images: List of images to combine
            
        Returns:
            Combined image
        """
        if not images:
            return np.array([])
        
        if len(images) == 1:
            return images[0]
        
        # Use a more conservative approach for image combination
        main_image = images[0].copy()
        combined_panels = None
        
        # Process additional images (legend, info panels, etc.)
        if len(images) > 1:
            # Stack additional images vertically if multiple
            additional_images = images[1:]
            if len(additional_images) == 1:
                combined_panels = additional_images[0]
            else:
                combined_panels = np.vstack(additional_images)
            
            # Resize panels to a reasonable size relative to main image
            main_height = main_image.shape[0]
            panel_height = combined_panels.shape[0]
            
            # If main image is very large, scale it down first
            max_main_height = 2000
            if main_height > max_main_height:
                scale_factor = max_main_height / main_height
                new_main_width = int(main_image.shape[1] * scale_factor)
                main_image = cv2.resize(main_image, (new_main_width, max_main_height))
                main_height = max_main_height
            
            # Scale panels to match main image height
            if panel_height != main_height:
                panel_aspect_ratio = combined_panels.shape[1] / combined_panels.shape[0]
                new_panel_width = int(main_height * panel_aspect_ratio)
                
                # Constrain panel width
                max_panel_width = min(500, main_image.shape[1] // 2)  # At most half the main image width
                new_panel_width = min(new_panel_width, max_panel_width)
                
                if new_panel_width > 50:  # Ensure minimum width
                    combined_panels = cv2.resize(combined_panels, (new_panel_width, main_height))
            
            # Combine horizontally
            return np.hstack([main_image, combined_panels])
        
        return main_image
    
    def add_info_panel(
        self,
        image: np.ndarray,
        detections: List[Dict],
        model_info: Dict
    ) -> np.ndarray:
        """
        Add information panel to image.
        
        Args:
            image: Input image
            detections: Detection results
            model_info: Model information
            
        Returns:
            Image with info panel
        """
        panel_height = 100
        panel_width = image.shape[1]
        
        # Create info panel
        panel = np.ones((panel_height, panel_width, 3), dtype=np.uint8) * 240
        
        # Add detection count
        det_count = len(detections)
        cv2.putText(
            panel, f"Detections: {det_count}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
        
        # Add model info
        model_name = model_info.get('model', 'Unknown')
        cv2.putText(
            panel, f"Model: {model_name}",
            (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )
        
        # Add confidence threshold
        conf_thresh = model_info.get('confidence_threshold', 0.0)
        cv2.putText(
            panel, f"Confidence >= {conf_thresh:.2f}",
            (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
        )
        
        # Add average confidence if detections exist
        if detections:
            avg_conf = np.mean([det['confidence'] for det in detections])
            cv2.putText(
                panel, f"Avg Confidence: {avg_conf:.2f}",
                (panel_width - 200, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )
        
        # Combine with original image
        return np.vstack([image, panel])