"""
Smart Object Batcher - Groups objects intelligently to minimize API calls
"""

import numpy as np
from typing import List, Dict, Tuple, Any
from PIL import Image
import logging
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN

logger = logging.getLogger(__name__)


class ObjectBatcher:
    """
    Groups objects intelligently for batch processing to minimize API calls.
    
    Strategies:
    1. Spatial proximity - Objects near each other
    2. Semantic similarity - Similar object types
    3. Size-based grouping - Small objects batched together
    4. Confidence-based - Low confidence objects prioritized
    """
    
    def __init__(self, config):
        self.config = config
        self.max_batch_size = config.max_batch_size
        
    def group_objects(self, objects: List[Any], image: np.ndarray) -> List[List[Any]]:
        """
        Group objects based on multiple criteria
        
        Args:
            objects: List of EnhancedObject instances
            image: Original image array
            
        Returns:
            List of object groups
        """
        if not objects:
            return []
            
        # Calculate grouping features
        features = self._extract_grouping_features(objects, image.shape)
        
        # Use DBSCAN for spatial clustering
        clustering = DBSCAN(eps=0.15, min_samples=1)  # eps is relative distance
        clusters = clustering.fit_predict(features)
        
        # Organize into groups
        groups = {}
        for i, cluster_id in enumerate(clusters):
            if cluster_id not in groups:
                groups[cluster_id] = []
            groups[cluster_id].append(objects[i])
        
        # Split large groups if needed
        final_groups = []
        for group in groups.values():
            if len(group) <= self.max_batch_size:
                final_groups.append(group)
            else:
                # Split into smaller batches
                for i in range(0, len(group), self.max_batch_size):
                    final_groups.append(group[i:i+self.max_batch_size])
        
        logger.info(f"Grouped {len(objects)} objects into {len(final_groups)} batches")
        
        return final_groups
    
    def prioritize_groups(self, groups: List[List[Any]]) -> List[Tuple[float, List[Any]]]:
        """
        Prioritize groups for processing order
        
        Returns:
            List of (priority_score, group) tuples, sorted by priority
        """
        prioritized = []
        
        for group in groups:
            priority = self._calculate_group_priority(group)
            prioritized.append((priority, group))
        
        # Sort by priority (higher first)
        prioritized.sort(key=lambda x: x[0], reverse=True)
        
        return prioritized
    
    def create_individual_object_images(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """
        Prepare individual object images for multi-image API processing
        
        Args:
            images: List of cropped object images
            
        Returns:
            List of processed individual object images (max 6)
        """
        if not images:
            return []
        
        # Limit to 6 objects for API constraints (6 objects + 1 context = 7 total)
        max_objects = 6
        limited_images = images[:max_objects]
        
        # Standard size for consistent processing
        target_size = 512  # Higher resolution for better object detail
        processed_images = []
        
        for i, img in enumerate(limited_images):
            if img is None or img.size == 0:
                continue
                
            h, w = img.shape[:2]
            
            # Calculate aspect-preserving resize
            if h > w:
                new_h = target_size
                new_w = int(w * target_size / h)
            else:
                new_w = target_size
                new_h = int(h * target_size / w)
            
            # Resize maintaining aspect ratio
            pil_img = Image.fromarray(img)
            resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            # Center on neutral background
            canvas = Image.new('RGB', (target_size, target_size), (245, 245, 245))  # Light gray
            x_offset = (target_size - new_w) // 2
            y_offset = (target_size - new_h) // 2
            canvas.paste(resized, (x_offset, y_offset))
            
            processed_images.append(np.array(canvas))
        
        logger.info(f"Prepared {len(processed_images)} individual object images for API processing")
        return processed_images

    def create_object_grid(self, images: List[np.ndarray]) -> np.ndarray:
        """
        DEPRECATED: Create a grid image from multiple object images
        
        This method is maintained for backward compatibility but is being phased out
        in favor of individual image processing for better GPT Vision accuracy.
        
        Args:
            images: List of cropped object images
            
        Returns:
            Grid image combining all objects
        """
        logger.warning("create_object_grid is deprecated. Use create_individual_object_images for better accuracy.")
        
        if not images:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        n = len(images)
        
        # Calculate grid dimensions
        cols = min(3, n)  # Max 3 columns
        rows = (n + cols - 1) // cols
        
        # Normalize sizes
        target_size = 256
        normalized = []
        for img in images:
            h, w = img.shape[:2]
            if h > w:
                new_h = target_size
                new_w = int(w * target_size / h)
            else:
                new_w = target_size
                new_h = int(h * target_size / w)
            
            # Resize
            pil_img = Image.fromarray(img)
            resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            # Pad to square
            padded = Image.new('RGB', (target_size, target_size), (128, 128, 128))
            x_offset = (target_size - new_w) // 2
            y_offset = (target_size - new_h) // 2
            padded.paste(resized, (x_offset, y_offset))
            
            normalized.append(np.array(padded))
        
        # Create grid
        grid_height = rows * target_size
        grid_width = cols * target_size
        grid = np.full((grid_height, grid_width, 3), 128, dtype=np.uint8)
        
        for i, img in enumerate(normalized):
            row = i // cols
            col = i % cols
            y = row * target_size
            x = col * target_size
            grid[y:y+target_size, x:x+target_size] = img
        
        # Add numbers to identify objects
        from PIL import ImageDraw, ImageFont
        pil_grid = Image.fromarray(grid)
        draw = ImageDraw.Draw(pil_grid)
        
        # Try to use a better font, fall back to default if not available
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
        except:
            font = ImageFont.load_default()
        
        for i in range(n):
            row = i // cols
            col = i % cols
            x = col * target_size + 10
            y = row * target_size + 10
            
            # Draw number with background
            text = str(i + 1)
            bbox = draw.textbbox((x, y), text, font=font)
            draw.rectangle(bbox, fill=(255, 255, 255))
            draw.text((x, y), text, fill=(0, 0, 0), font=font)
        
        return np.array(pil_grid)
    
    def _extract_grouping_features(self, objects: List[Any], image_shape: Tuple) -> np.ndarray:
        """Extract features for grouping objects"""
        features = []
        img_h, img_w = image_shape[:2]
        
        for obj in objects:
            # Spatial features (normalized)
            cx = (obj.bbox[0] + obj.bbox[2]) / (2 * img_w)
            cy = (obj.bbox[1] + obj.bbox[3]) / (2 * img_h)
            
            # Size features (normalized)
            width = (obj.bbox[2] - obj.bbox[0]) / img_w
            height = (obj.bbox[3] - obj.bbox[1]) / img_h
            area = width * height
            
            # Confidence feature
            conf = obj.yoloe_confidence
            
            # Combine features with weights
            feature_vector = [
                cx * 2,  # Weight spatial features more
                cy * 2,
                width,
                height,
                area,
                conf
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def _calculate_group_priority(self, group: List[Any]) -> float:
        """Calculate processing priority for a group"""
        if not group:
            return 0
        
        # Factors for priority
        avg_confidence = np.mean([obj.yoloe_confidence for obj in group])
        avg_size = np.mean([(obj.bbox[2]-obj.bbox[0])*(obj.bbox[3]-obj.bbox[1]) for obj in group])
        has_generic = any(obj.yoloe_class == 'object' for obj in group)
        
        # Priority calculation
        priority = 0
        
        # Low confidence = high priority
        priority += (1 - avg_confidence) * 0.4
        
        # Large objects = high priority
        priority += min(avg_size / 100000, 1) * 0.3
        
        # Generic objects = high priority
        if has_generic:
            priority += 0.3
        
        return priority
    
    def should_batch_objects(self, obj1: Any, obj2: Any) -> bool:
        """Determine if two objects should be batched together"""
        # Check spatial proximity
        dist = self._calculate_bbox_distance(obj1.bbox, obj2.bbox)
        if dist > 200:  # Too far apart
            return False
        
        # Check size similarity
        size1 = (obj1.bbox[2] - obj1.bbox[0]) * (obj1.bbox[3] - obj1.bbox[1])
        size2 = (obj2.bbox[2] - obj2.bbox[0]) * (obj2.bbox[3] - obj2.bbox[1])
        size_ratio = max(size1, size2) / (min(size1, size2) + 1e-6)
        
        if size_ratio > 4:  # Too different in size
            return False
        
        # Check confidence similarity
        conf_diff = abs(obj1.yoloe_confidence - obj2.yoloe_confidence)
        if conf_diff > 0.5:
            return False
        
        return True
    
    def _calculate_bbox_distance(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate distance between two bounding boxes"""
        # Use center points
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        
        return np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)