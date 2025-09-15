"""
Visualization pipeline for YOLOE detection results.

This module provides a comprehensive visualization system that combines
detection results with rich visual overlays and information panels.
"""

import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import logging

from .utils.image_processing import ImageProcessor
from .utils.drawing import DrawingUtils

logger = logging.getLogger(__name__)


class Visualizer:
    """
    Comprehensive visualization system for YOLOE detection results.
    
    Features:
    - Bounding box and segmentation mask overlays
    - Class legends and confidence histograms  
    - Information panels with model statistics
    - Flexible styling and layout options
    """
    
    def __init__(
        self,
        font_scale: float = 0.6,
        thickness: int = 2,
        mask_alpha: float = 0.5,
        show_confidence: bool = True,
        show_masks: bool = True,
        show_boxes: bool = True,
        show_relationships: bool = False,
        relationship_line_thickness: int = 2,
        relationship_confidence_labels: bool = True
    ):
        """
        Initialize visualizer.
        
        Args:
            font_scale: Font scale for text rendering
            thickness: Line thickness for drawing
            mask_alpha: Transparency for segmentation masks
            show_confidence: Whether to show confidence scores
            show_masks: Whether to show segmentation masks
            show_boxes: Whether to show bounding boxes
            show_relationships: Whether to show parent-child relationship lines
            relationship_line_thickness: Line thickness for relationship connections
            relationship_confidence_labels: Whether to show confidence scores on relationship lines
        """
        self.font_scale = font_scale
        self.thickness = thickness
        self.mask_alpha = mask_alpha
        self.show_confidence = show_confidence
        self.show_masks = show_masks
        self.show_boxes = show_boxes
        self.show_relationships = show_relationships
        self.relationship_line_thickness = relationship_line_thickness
        self.relationship_confidence_labels = relationship_confidence_labels
        
        # Initialize utility classes
        self.image_processor = ImageProcessor()
        self.drawing_utils = DrawingUtils(font_scale, thickness)
        
    def visualize_detections(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        detection_results: Dict,
        output_path: Optional[Union[str, Path]] = None,
        include_legend: bool = True,
        include_info_panel: bool = True,
        include_histogram: bool = False,
        show_relationships: Optional[bool] = None
    ) -> np.ndarray:
        """
        Create comprehensive visualization of detection results.
        
        Args:
            image: Input image (path, numpy array, or PIL Image)
            detection_results: Detection results from YOLOEDetector
            output_path: Optional path to save visualization
            include_legend: Whether to include class legend
            include_info_panel: Whether to include information panel
            include_histogram: Whether to include confidence histogram
            show_relationships: Override instance setting for relationship visualization
            
        Returns:
            Visualization image as numpy array
        """
        # Load and process image
        if isinstance(image, (str, Path)):
            img_array = self.image_processor.load_image(str(image))
        elif isinstance(image, Image.Image):
            img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        elif isinstance(image, np.ndarray):
            img_array = image.copy()
        else:
            raise ValueError("Unsupported image format")
        
        # Extract detection data
        detections = detection_results.get('detections', [])
        model_info = detection_results.get('model_info', {})
        
        # Draw detections on image
        main_image = self.drawing_utils.draw_all_detections(
            img_array,
            detections,
            show_masks=self.show_masks,
            show_boxes=self.show_boxes,
            mask_alpha=self.mask_alpha
        )
        
        # Draw relationships if enabled and available
        use_relationships = show_relationships if show_relationships is not None else self.show_relationships
        if use_relationships and detection_results.get('relationships'):
            main_image = self._draw_relationships(main_image, detections, detection_results.get('relationships', {}))
        
        # Add information panel if requested
        if include_info_panel:
            main_image = self.drawing_utils.add_info_panel(
                main_image, detections, model_info
            )
        
        # Create additional panels
        panels = []
        
        if include_legend and detections:
            legend = self.drawing_utils.create_legend(detections)
            panels.append(legend)
        
        if include_histogram and detections:
            histogram = self.drawing_utils.create_confidence_histogram(detections)
            panels.append(histogram)
        
        # Combine main image with panels
        if panels:
            # Combine panels vertically if multiple
            if len(panels) > 1:
                combined_panels = np.vstack(panels)
            else:
                combined_panels = panels[0]
            
            # Resize panels to match image height with bounds checking
            if combined_panels.shape[0] != main_image.shape[0]:
                aspect_ratio = combined_panels.shape[1] / combined_panels.shape[0]
                
                # Constrain panel width to reasonable bounds (max 500px)
                max_panel_width = 500
                new_width = int(main_image.shape[0] * aspect_ratio)
                new_width = min(new_width, max_panel_width)
                
                # If the calculated width is still reasonable, resize to match image height
                # Otherwise, keep original panel size and let combine_images_horizontal handle it
                if new_width > 50:  # Minimum reasonable width
                    combined_panels = cv2.resize(
                        combined_panels, (new_width, main_image.shape[0])
                    )
            
            # Combine horizontally
            final_image = self.drawing_utils.combine_images_horizontal([
                main_image, combined_panels
            ])
        else:
            final_image = main_image
        
        # Save if output path provided
        if output_path:
            success = self.image_processor.save_image(final_image, str(output_path))
            if success:
                logger.info(f"Visualization saved to: {output_path}")
            else:
                logger.error(f"Failed to save visualization to: {output_path}")
        
        return final_image
    
    def create_detection_summary(
        self,
        detection_results: Dict,
        summary_width: int = 600,
        summary_height: int = 400
    ) -> np.ndarray:
        """
        Create a summary visualization without the original image.
        
        Args:
            detection_results: Detection results from YOLOEDetector
            summary_width: Width of summary image
            summary_height: Height of summary image
            
        Returns:
            Summary image as numpy array
        """
        detections = detection_results.get('detections', [])
        model_info = detection_results.get('model_info', {})
        
        # Create base summary image
        summary = np.ones((summary_height, summary_width, 3), dtype=np.uint8) * 240
        
        # Add title
        cv2.putText(
            summary, "Detection Summary",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2
        )
        
        # Add model information
        y_offset = 80
        model_name = model_info.get('model', 'Unknown')
        cv2.putText(
            summary, f"Model: {model_name}",
            (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
        
        y_offset += 40
        cv2.putText(
            summary, f"Total Detections: {len(detections)}",
            (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
        
        # Add detection statistics
        if detections:
            # Calculate statistics
            confidences = [det['confidence'] for det in detections]
            avg_conf = np.mean(confidences)
            max_conf = max(confidences)
            min_conf = min(confidences)
            
            # Count unique classes
            unique_classes = set(det['class_name'] for det in detections)
            
            y_offset += 40
            cv2.putText(
                summary, f"Unique Classes: {len(unique_classes)}",
                (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )
            
            y_offset += 30
            cv2.putText(
                summary, f"Confidence - Avg: {avg_conf:.2f}, Max: {max_conf:.2f}, Min: {min_conf:.2f}",
                (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )
            
            # Add relationship information if available
            relationships_metadata = detection_results.get('relationships', {})
            if relationships_metadata:
                y_offset += 40
                cv2.putText(
                    summary, "Relationship Analysis:",
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
                )
                
                total_relationships = relationships_metadata.get('total_relationships', 0)
                objects_with_parents = relationships_metadata.get('objects_with_parents', 0)
                objects_with_children = relationships_metadata.get('objects_with_children', 0)
                hierarchy_levels = relationships_metadata.get('hierarchy_levels', 0)
                
                y_offset += 30
                cv2.putText(
                    summary, f"Relationships Found: {total_relationships}",
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
                
                y_offset += 25
                cv2.putText(
                    summary, f"Parent Objects: {objects_with_children}",
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
                
                y_offset += 25
                cv2.putText(
                    summary, f"Child Objects: {objects_with_parents}",
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
                
                y_offset += 25
                cv2.putText(
                    summary, f"Hierarchy Depth: {hierarchy_levels}",
                    (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
            
            # Add class distribution
            y_offset += 50
            cv2.putText(
                summary, "Class Distribution:",
                (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )
            
            # Count occurrences of each class
            class_counts = {}
            for det in detections:
                class_name = det['class_name']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            # Sort by count
            sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
            
            y_offset += 30
            for class_name, count in sorted_classes[:10]:  # Show top 10 classes
                color = self.drawing_utils.get_color(class_name)
                
                # Draw color indicator
                cv2.rectangle(summary, (20, y_offset - 10), (35, y_offset + 5), color, -1)
                cv2.rectangle(summary, (20, y_offset - 10), (35, y_offset + 5), (0, 0, 0), 1)
                
                # Draw class name and count
                cv2.putText(
                    summary, f"{class_name}: {count}",
                    (45, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
                
                y_offset += 25
                
                if y_offset > summary_height - 20:  # Prevent overflow
                    break
        
        return summary
    
    def create_comparison_grid(
        self,
        images_and_results: List[Tuple[Union[str, np.ndarray], Dict]],
        grid_cols: int = 2,
        target_size: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """
        Create a grid comparison of multiple detection results.
        
        Args:
            images_and_results: List of (image, detection_results) tuples
            grid_cols: Number of columns in the grid
            target_size: Target size for each image in grid
            
        Returns:
            Grid comparison image
        """
        if not images_and_results:
            raise ValueError("No images provided for comparison")
        
        # Set default target size
        if target_size is None:
            target_size = (400, 300)
        
        # Process each image
        processed_images = []
        for image, results in images_and_results:
            # Load image
            if isinstance(image, str):
                img_array = self.image_processor.load_image(image)
            else:
                img_array = image.copy()
            
            # Resize to target size
            img_array = cv2.resize(img_array, target_size)
            
            # Draw detections
            detections = results.get('detections', [])
            visualized = self.drawing_utils.draw_all_detections(
                img_array, detections, show_masks=self.show_masks, 
                show_boxes=self.show_boxes, mask_alpha=self.mask_alpha
            )
            
            # Add detection count overlay
            det_count = len(detections)
            cv2.rectangle(visualized, (5, 5), (120, 35), (0, 0, 0), -1)
            cv2.putText(
                visualized, f"Detections: {det_count}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
            )
            
            processed_images.append(visualized)
        
        # Create grid
        grid_rows = (len(processed_images) + grid_cols - 1) // grid_cols
        
        # Pad with empty images if needed
        while len(processed_images) < grid_rows * grid_cols:
            empty_image = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
            processed_images.append(empty_image)
        
        # Arrange in grid
        rows = []
        for row in range(grid_rows):
            row_images = processed_images[row * grid_cols:(row + 1) * grid_cols]
            row_combined = np.hstack(row_images)
            rows.append(row_combined)
        
        grid_image = np.vstack(rows)
        
        return grid_image
    
    def create_animated_visualization(
        self,
        images_and_results: List[Tuple[Union[str, np.ndarray], Dict]],
        output_path: str,
        fps: int = 2,
        include_legend: bool = True
    ) -> bool:
        """
        Create animated visualization from multiple detection results.
        
        Args:
            images_and_results: List of (image, detection_results) tuples
            output_path: Output path for video file
            fps: Frames per second
            include_legend: Whether to include legend
            
        Returns:
            True if successful, False otherwise
        """
        if not images_and_results:
            return False
        
        try:
            # Process first image to get dimensions
            first_image, first_results = images_and_results[0]
            first_vis = self.visualize_detections(
                first_image, first_results, 
                include_legend=include_legend,
                include_info_panel=True
            )
            
            height, width = first_vis.shape[:2]
            
            # Initialize video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # Process each frame
            for image, results in images_and_results:
                frame = self.visualize_detections(
                    image, results,
                    include_legend=include_legend,
                    include_info_panel=True
                )
                
                # Ensure consistent size
                if frame.shape[:2] != (height, width):
                    frame = cv2.resize(frame, (width, height))
                
                video_writer.write(frame)
            
            video_writer.release()
            logger.info(f"Animated visualization saved to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create animated visualization: {e}")
            return False
    
    def set_style(
        self,
        font_scale: Optional[float] = None,
        thickness: Optional[int] = None,
        mask_alpha: Optional[float] = None
    ):
        """
        Update visualization style parameters.
        
        Args:
            font_scale: New font scale
            thickness: New line thickness
            mask_alpha: New mask transparency
        """
        if font_scale is not None:
            self.font_scale = font_scale
            self.drawing_utils.font_scale = font_scale
            
        if thickness is not None:
            self.thickness = thickness
            self.drawing_utils.thickness = thickness
            
        if mask_alpha is not None:
            self.mask_alpha = mask_alpha
    
    def _draw_relationships(self, image: np.ndarray, detections: List[Dict], relationships_metadata: Dict) -> np.ndarray:
        """
        Draw parent-child relationship lines on the image.
        
        Args:
            image: Image to draw on
            detections: List of detection objects with relationship information
            relationships_metadata: Relationship metadata from analysis
            
        Returns:
            Image with relationship lines drawn
        """
        if not detections:
            return image
        
        # Create a mapping from object ID to detection for quick lookup
        id_to_detection = {}
        for detection in detections:
            if 'id' in detection:
                id_to_detection[detection['id']] = detection
        
        # Draw relationship lines
        for detection in detections:
            if 'parent_id' in detection and detection.get('parent_id'):
                parent_id = detection['parent_id']
                parent_detection = id_to_detection.get(parent_id)
                
                if parent_detection:
                    # Calculate centers of bounding boxes
                    child_center = self._get_bbox_center(detection['bbox'])
                    parent_center = self._get_bbox_center(parent_detection['bbox'])
                    
                    # Get relationship confidence
                    relationship_conf = detection.get('relationship_confidence', 0.0)
                    
                    # Choose line color based on confidence
                    if relationship_conf >= 0.8:
                        line_color = (0, 255, 0)  # Green for high confidence
                    elif relationship_conf >= 0.6:
                        line_color = (0, 255, 255)  # Yellow for medium confidence
                    else:
                        line_color = (0, 165, 255)  # Orange for low confidence
                    
                    # Draw relationship line
                    cv2.line(
                        image, 
                        child_center, 
                        parent_center, 
                        line_color, 
                        self.relationship_line_thickness
                    )
                    
                    # Draw confidence label if enabled
                    if self.relationship_confidence_labels and relationship_conf > 0:
                        # Calculate midpoint for label placement
                        mid_x = (child_center[0] + parent_center[0]) // 2
                        mid_y = (child_center[1] + parent_center[1]) // 2
                        
                        # Draw confidence score
                        conf_text = f"{relationship_conf:.2f}"
                        text_size = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                        
                        # Background rectangle for better readability
                        cv2.rectangle(
                            image,
                            (mid_x - text_size[0]//2 - 2, mid_y - text_size[1] - 2),
                            (mid_x + text_size[0]//2 + 2, mid_y + 2),
                            (0, 0, 0),
                            -1
                        )
                        
                        # Text
                        cv2.putText(
                            image,
                            conf_text,
                            (mid_x - text_size[0]//2, mid_y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.4,
                            (255, 255, 255),
                            1
                        )
        
        return image
    
    def _get_bbox_center(self, bbox: List[float]) -> Tuple[int, int]:
        """
        Get the center point of a bounding box.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Center point (x, y)
        """
        x1, y1, x2, y2 = bbox
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)
        return (center_x, center_y)