"""
Spatial analysis module for detecting spatial relationships between objects.

*** IMPORTANT: This is NOT the UI grouping system ***

This module analyzes SPATIAL CONTAINMENT relationships (e.g., finding when a handle 
is physically inside a door). It does NOT create the categorical groups you see in 
the UI like "Cabinetry (7 items)".

For UI categorical grouping, see: web_app_cropped.py -> classify_objects() function

This module provides functionality to analyze spatial relationships between
detected objects based on their bounding boxes, including containment,
proximity, alignment, and size ratios.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import logging
from .models import DetectionWithRelationships, Relationship, RelationshipType

logger = logging.getLogger(__name__)


class SpatialAnalyzer:
    """
    Analyzes spatial relationships between detected objects.
    
    This class provides methods to detect various types of spatial
    relationships including containment, proximity, alignment, and
    size-based relationships between objects.
    """
    
    def __init__(self, 
                 containment_threshold: float = 0.75,
                 proximity_threshold: float = 50,
                 size_ratio_min: float = 0.1,
                 size_ratio_max: float = 0.8,
                 alignment_threshold: float = 0.3):
        """
        Initialize spatial analyzer with configuration parameters.
        
        Args:
            containment_threshold: Minimum overlap ratio for containment (0-1)
            proximity_threshold: Maximum distance in pixels for proximity
            size_ratio_min: Minimum child/parent size ratio
            size_ratio_max: Maximum child/parent size ratio
            alignment_threshold: Minimum overlap for alignment detection (0-1)
        """
        self.containment_threshold = containment_threshold
        self.proximity_threshold = proximity_threshold
        self.size_ratio_min = size_ratio_min
        self.size_ratio_max = size_ratio_max
        self.alignment_threshold = alignment_threshold
        
        logger.info(f"SpatialAnalyzer initialized with thresholds: "
                   f"containment={containment_threshold}, "
                   f"proximity={proximity_threshold}, "
                   f"size_ratio=[{size_ratio_min}, {size_ratio_max}], "
                   f"alignment={alignment_threshold}")
    
    def analyze_relationships(self, detections: List[Union[Dict, DetectionWithRelationships]]) -> Dict[Tuple[str, str], float]:
        """
        Analyze spatial relationships between all pairs of detections.
        
        Args:
            detections: List of detection objects or dictionaries
            
        Returns:
            Dictionary mapping (parent_id, child_id) tuples to relationship scores
        """
        if len(detections) < 2:
            logger.debug("Less than 2 detections, no relationships possible")
            return {}
        
        relationships = {}
        
        # Convert to enhanced format if needed
        enhanced_detections = self._ensure_enhanced_format(detections)
        
        logger.debug(f"Analyzing spatial relationships for {len(enhanced_detections)} objects")
        
        for i, potential_parent in enumerate(enhanced_detections):
            for j, potential_child in enumerate(enhanced_detections):
                if i == j:
                    continue
                
                # Calculate spatial relationship score
                score = self._calculate_spatial_score(potential_parent, potential_child)
                
                if score > 0.3:  # Only store meaningful relationships
                    relationships[(potential_parent.id, potential_child.id)] = score
                    
                    logger.debug(f"Spatial relationship: {potential_parent.class_name}({potential_parent.id}) -> "
                               f"{potential_child.class_name}({potential_child.id}): {score:.3f}")
        
        logger.info(f"Found {len(relationships)} spatial relationships above threshold")
        return relationships
    
    def _calculate_spatial_score(self, parent: DetectionWithRelationships, 
                                child: DetectionWithRelationships) -> float:
        """
        Calculate overall spatial relationship score between two objects.
        
        Args:
            parent: Potential parent object
            child: Potential child object
            
        Returns:
            Spatial relationship score (0-1)
        """
        try:
            # Individual spatial metrics
            containment_score = self.calculate_containment(child.bbox, parent.bbox)
            size_ratio_score = self.calculate_size_ratio(child.bbox, parent.bbox)
            proximity_score = self.calculate_proximity(child.bbox, parent.bbox)
            alignment_score = self.calculate_alignment(child.bbox, parent.bbox)
            
            # Weighted combination of spatial factors
            # Containment is most important for parent-child relationships
            spatial_score = (
                containment_score * 0.5 +      # Primary indicator
                size_ratio_score * 0.25 +      # Important for validity
                proximity_score * 0.15 +       # Supporting factor
                alignment_score * 0.1          # Minor factor
            )
            
            # Boost score if strong containment is present
            if containment_score > 0.8:
                spatial_score *= 1.2
            
            # Reduce score if size ratio is unrealistic
            if size_ratio_score < 0.1:
                spatial_score *= 0.5
            
            # Store detailed spatial features for analysis
            child.spatial_features.update({
                f'containment_in_{parent.id}': containment_score,
                f'size_ratio_to_{parent.id}': size_ratio_score,
                f'proximity_to_{parent.id}': proximity_score,
                f'alignment_with_{parent.id}': alignment_score,
                f'spatial_score_with_{parent.id}': spatial_score
            })
            
            return min(1.0, spatial_score)  # Cap at 1.0
            
        except Exception as e:
            logger.warning(f"Error calculating spatial score between "
                         f"{parent.id} and {child.id}: {e}")
            return 0.0
    
    def calculate_containment(self, inner_bbox: List[float], outer_bbox: List[float]) -> float:
        """
        Calculate how much the inner bbox is contained within the outer bbox.
        
        Args:
            inner_bbox: Bounding box [x1, y1, x2, y2] potentially inside
            outer_bbox: Bounding box [x1, y1, x2, y2] potentially containing
            
        Returns:
            Containment ratio (0-1), where 1 means inner is completely inside outer
        """
        try:
            intersection_area = self.bbox_intersection_area(inner_bbox, outer_bbox)
            inner_area = self.bbox_area(inner_bbox)
            
            if inner_area <= 0:
                return 0.0
            
            containment_ratio = intersection_area / inner_area
            
            # Apply threshold for meaningful containment
            if containment_ratio >= self.containment_threshold:
                return containment_ratio
            else:
                # Gradual falloff below threshold
                return containment_ratio * (containment_ratio / self.containment_threshold)
            
        except Exception as e:
            logger.warning(f"Error calculating containment: {e}")
            return 0.0
    
    def calculate_size_ratio(self, smaller_bbox: List[float], larger_bbox: List[float]) -> float:
        """
        Calculate size ratio score for parent-child relationship validity.
        
        Args:
            smaller_bbox: Potentially smaller bounding box
            larger_bbox: Potentially larger bounding box
            
        Returns:
            Size ratio score (0-1), higher when ratio is in realistic range
        """
        try:
            smaller_area = self.bbox_area(smaller_bbox)
            larger_area = self.bbox_area(larger_bbox)
            
            if larger_area <= smaller_area:
                return 0.0  # Parent should be larger than child
            
            ratio = smaller_area / larger_area
            
            # Score based on realistic parent-child size ratios
            if self.size_ratio_min <= ratio <= self.size_ratio_max:
                # Linear scoring within acceptable range
                mid_point = (self.size_ratio_min + self.size_ratio_max) / 2
                if ratio <= mid_point:
                    # Closer to min = higher score (smaller children preferred)
                    return 1.0 - (ratio - self.size_ratio_min) / (mid_point - self.size_ratio_min) * 0.2
                else:
                    # Closer to max = lower score
                    return 0.8 - (ratio - mid_point) / (self.size_ratio_max - mid_point) * 0.6
            else:
                # Outside acceptable range
                return 0.0
                
        except Exception as e:
            logger.warning(f"Error calculating size ratio: {e}")
            return 0.0
    
    def calculate_proximity(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate proximity score based on distance between bounding box centers.
        
        Args:
            bbox1: First bounding box [x1, y1, x2, y2]
            bbox2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            Proximity score (0-1), where 1 means very close or overlapping
        """
        try:
            center1 = self.bbox_center(bbox1)
            center2 = self.bbox_center(bbox2)
            
            distance = np.linalg.norm(np.array(center1) - np.array(center2))
            
            if distance <= 0:
                return 1.0  # Same position
            
            # Normalize by proximity threshold
            if distance <= self.proximity_threshold:
                return 1.0 - (distance / self.proximity_threshold)
            else:
                # Gradual falloff beyond threshold
                return max(0.0, 1.0 - (distance / (self.proximity_threshold * 3)))
                
        except Exception as e:
            logger.warning(f"Error calculating proximity: {e}")
            return 0.0
    
    def calculate_alignment(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate alignment score based on shared horizontal/vertical space.
        
        Args:
            bbox1: First bounding box [x1, y1, x2, y2]
            bbox2: Second bounding box [x1, y1, x2, y2]
            
        Returns:
            Alignment score (0-1), where 1 means perfect alignment
        """
        try:
            # Check horizontal overlap (shared x-axis space)
            x_overlap = self.range_overlap(bbox1[0], bbox1[2], bbox2[0], bbox2[2])
            x_total = max(bbox1[2], bbox2[2]) - min(bbox1[0], bbox2[0])
            x_alignment = x_overlap / x_total if x_total > 0 else 0
            
            # Check vertical overlap (shared y-axis space)
            y_overlap = self.range_overlap(bbox1[1], bbox1[3], bbox2[1], bbox2[3])
            y_total = max(bbox1[3], bbox2[3]) - min(bbox1[1], bbox2[1])
            y_alignment = y_overlap / y_total if y_total > 0 else 0
            
            # Use the better alignment (horizontal or vertical)
            alignment_score = max(x_alignment, y_alignment)
            
            # Apply threshold
            if alignment_score >= self.alignment_threshold:
                return alignment_score
            else:
                return alignment_score * (alignment_score / self.alignment_threshold)
                
        except Exception as e:
            logger.warning(f"Error calculating alignment: {e}")
            return 0.0
    
    # Utility methods for bounding box calculations
    
    @staticmethod
    def bbox_area(bbox: List[float]) -> float:
        """Calculate area of bounding box."""
        return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
    
    @staticmethod
    def bbox_center(bbox: List[float]) -> Tuple[float, float]:
        """Calculate center point of bounding box."""
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    
    @staticmethod
    def bbox_intersection_area(bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate intersection area between two bounding boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 > x1 and y2 > y1:
            return (x2 - x1) * (y2 - y1)
        else:
            return 0.0
    
    @staticmethod
    def range_overlap(start1: float, end1: float, start2: float, end2: float) -> float:
        """Calculate overlap between two 1D ranges."""
        overlap_start = max(start1, start2)
        overlap_end = min(end1, end2)
        return max(0, overlap_end - overlap_start)
    
    def _ensure_enhanced_format(self, detections: List[Union[Dict, DetectionWithRelationships]]) -> List[DetectionWithRelationships]:
        """
        Convert detections to enhanced format if needed.
        
        Args:
            detections: List of detection objects or dictionaries
            
        Returns:
            List of DetectionWithRelationships objects
        """
        enhanced = []
        
        for i, detection in enumerate(detections):
            if isinstance(detection, DetectionWithRelationships):
                enhanced.append(detection)
            elif isinstance(detection, dict):
                # Convert dictionary to enhanced format
                if 'id' not in detection:
                    # Generate ID if missing
                    bbox_hash = hash(tuple(detection['bbox']))
                    detection['id'] = f"obj_{i}_{abs(bbox_hash) % 10000}"
                
                enhanced_det = DetectionWithRelationships.from_detection(detection, detection['id'])
                enhanced.append(enhanced_det)
            else:
                logger.warning(f"Unknown detection format: {type(detection)}")
                continue
        
        return enhanced
    
    def get_containment_matrix(self, detections: List[Union[Dict, DetectionWithRelationships]]) -> np.ndarray:
        """
        Generate containment matrix for all detection pairs.
        
        Args:
            detections: List of detection objects
            
        Returns:
            NxN matrix where element [i,j] is containment score of detection j in detection i
        """
        enhanced_detections = self._ensure_enhanced_format(detections)
        n = len(enhanced_detections)
        matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    matrix[i, j] = self.calculate_containment(
                        enhanced_detections[j].bbox,  # Inner (potential child)
                        enhanced_detections[i].bbox   # Outer (potential parent)
                    )
        
        return matrix
    
    def create_relationships_from_scores(self, detections: List[Union[Dict, DetectionWithRelationships]], 
                                       scores: Dict[Tuple[str, str], float],
                                       min_confidence: float = 0.5) -> List[Relationship]:
        """
        Create Relationship objects from spatial scores.
        
        Args:
            detections: List of detection objects
            scores: Dictionary of relationship scores
            min_confidence: Minimum confidence for creating relationships
            
        Returns:
            List of Relationship objects
        """
        relationships = []
        enhanced_detections = self._ensure_enhanced_format(detections)
        
        for (parent_id, child_id), score in scores.items():
            if score >= min_confidence:
                relationship = Relationship(
                    source_id=parent_id,
                    target_id=child_id,
                    relationship_type=RelationshipType.PARENT_CHILD,
                    confidence=score,
                    evidence={
                        'spatial_score': score,
                        'analysis_method': 'spatial_containment',
                        'containment_threshold': self.containment_threshold,
                        'size_ratio_range': [self.size_ratio_min, self.size_ratio_max]
                    }
                )
                relationships.append(relationship)
        
        logger.info(f"Created {len(relationships)} spatial relationships")
        return relationships