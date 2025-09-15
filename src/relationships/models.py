"""
Data models and structures for relationship analysis.

This module defines the core data structures used throughout the
relationship analysis system, including enhanced detection objects
and relationship metadata.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Set, Union
from enum import Enum
import numpy as np
import json


class RelationshipType(Enum):
    """Types of relationships between objects."""
    PARENT_CHILD = "parent_child"
    SIBLING = "sibling"
    GROUPED = "grouped"
    ADJACENT = "adjacent"
    CONTAINED = "contained"


class RelationshipConfidence(Enum):
    """Confidence levels for relationships."""
    HIGH = 0.8      # Strong spatial and semantic match
    MEDIUM = 0.6    # Good spatial or semantic match
    LOW = 0.4       # Weak match, needs validation


@dataclass
class DetectionWithRelationships:
    """Enhanced detection object with relationship capabilities."""
    
    # Original detection fields (preserved for compatibility)
    id: str
    bbox: List[float]                    # [x1, y1, x2, y2]
    confidence: float
    class_name: str
    class_id: int
    mask: Optional[np.ndarray] = None
    
    # Relationship fields
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    sibling_ids: List[str] = field(default_factory=list)
    relationship_confidence: float = 0.0
    spatial_features: Dict = field(default_factory=dict)
    visual_features: Dict = field(default_factory=dict)
    semantic_features: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Initialize collections if None."""
        if self.children_ids is None:
            self.children_ids = []
        if self.sibling_ids is None:
            self.sibling_ids = []
        if self.spatial_features is None:
            self.spatial_features = {}
        if self.visual_features is None:
            self.visual_features = {}
        if self.semantic_features is None:
            self.semantic_features = {}
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            'id': self.id,
            'bbox': self.bbox,
            'confidence': self.confidence,
            'class_name': self.class_name,
            'class_id': self.class_id,
            'parent_id': self.parent_id,
            'children_ids': self.children_ids,
            'sibling_ids': self.sibling_ids,
            'relationship_confidence': self.relationship_confidence,
            'spatial_features': self.spatial_features,
            'visual_features': self.visual_features,
            'semantic_features': self.semantic_features
        }
        
        # Handle numpy mask serialization
        if self.mask is not None:
            result['mask'] = self.mask.tolist() if isinstance(self.mask, np.ndarray) else self.mask
        else:
            result['mask'] = None
            
        return result
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'DetectionWithRelationships':
        """Create from dictionary (JSON deserialization)."""
        # Handle mask reconstruction
        mask = data.get('mask')
        if mask is not None and isinstance(mask, list):
            mask = np.array(mask)
        
        return cls(
            id=data['id'],
            bbox=data['bbox'],
            confidence=data['confidence'],
            class_name=data['class_name'],
            class_id=data['class_id'],
            mask=mask,
            parent_id=data.get('parent_id'),
            children_ids=data.get('children_ids', []),
            sibling_ids=data.get('sibling_ids', []),
            relationship_confidence=data.get('relationship_confidence', 0.0),
            spatial_features=data.get('spatial_features', {}),
            visual_features=data.get('visual_features', {}),
            semantic_features=data.get('semantic_features', {})
        )
    
    @classmethod
    def from_detection(cls, detection: Dict, object_id: str = None) -> 'DetectionWithRelationships':
        """Create from standard detection dictionary."""
        if object_id is None:
            # Generate ID from detection if not provided
            bbox_hash = hash(tuple(detection['bbox']))
            object_id = f"obj_{detection.get('class_id', 0)}_{abs(bbox_hash) % 10000}"
        
        return cls(
            id=object_id,
            bbox=detection['bbox'],
            confidence=detection['confidence'],
            class_name=detection['class_name'],
            class_id=detection['class_id'],
            mask=detection.get('mask')
        )


@dataclass
class Relationship:
    """Represents a relationship between two objects."""
    source_id: str
    target_id: str
    relationship_type: RelationshipType
    confidence: float
    evidence: Dict = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Initialize evidence if None."""
        if self.evidence is None:
            self.evidence = {}
        if self.metadata is None:
            self.metadata = {}
    
    def __hash__(self):
        """Make relationship hashable for sets."""
        return hash((self.source_id, self.target_id, self.relationship_type))
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'source_id': self.source_id,
            'target_id': self.target_id,
            'relationship_type': self.relationship_type.value,
            'confidence': self.confidence,
            'evidence': self.evidence,
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Relationship':
        """Create from dictionary (JSON deserialization)."""
        return cls(
            source_id=data['source_id'],
            target_id=data['target_id'],
            relationship_type=RelationshipType(data['relationship_type']),
            confidence=data['confidence'],
            evidence=data.get('evidence', {}),
            metadata=data.get('metadata', {})
        )


@dataclass
class ObjectHierarchy:
    """Represents complete hierarchy of detected objects."""
    root_objects: List[DetectionWithRelationships]
    all_objects: Dict[str, DetectionWithRelationships]
    relationships: List[Relationship]
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Initialize metadata if None."""
        if self.metadata is None:
            self.metadata = {}
    
    def get_descendants(self, object_id: str) -> List[DetectionWithRelationships]:
        """Get all descendants of an object."""
        descendants = []
        obj = self.all_objects.get(object_id)
        if obj:
            for child_id in obj.children_ids:
                child = self.all_objects.get(child_id)
                if child:
                    descendants.append(child)
                    descendants.extend(self.get_descendants(child_id))
        return descendants
    
    def get_ancestors(self, object_id: str) -> List[DetectionWithRelationships]:
        """Get all ancestors of an object."""
        ancestors = []
        obj = self.all_objects.get(object_id)
        if obj and obj.parent_id:
            parent = self.all_objects.get(obj.parent_id)
            if parent:
                ancestors.append(parent)
                ancestors.extend(self.get_ancestors(obj.parent_id))
        return ancestors
    
    def get_siblings(self, object_id: str) -> List[DetectionWithRelationships]:
        """Get all siblings of an object."""
        siblings = []
        obj = self.all_objects.get(object_id)
        if obj:
            for sibling_id in obj.sibling_ids:
                sibling = self.all_objects.get(sibling_id)
                if sibling:
                    siblings.append(sibling)
        return siblings
    
    def get_depth(self, object_id: str, visited: Set[str] = None) -> int:
        """Calculate depth of object in hierarchy."""
        if visited is None:
            visited = set()
        
        if object_id in visited:
            return 0  # Cycle detected
        
        visited.add(object_id)
        obj = self.all_objects.get(object_id)
        
        if not obj or not obj.parent_id:
            return 1  # Root object
        
        return 1 + self.get_depth(obj.parent_id, visited)
    
    def get_max_depth(self) -> int:
        """Get maximum depth in the hierarchy."""
        if not self.all_objects:
            return 0
        
        return max(self.get_depth(obj_id) for obj_id in self.all_objects.keys())
    
    def get_root_objects(self) -> List[str]:
        """Get IDs of all root objects (no parents)."""
        return [obj.id for obj in self.root_objects]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'root_objects': [obj.to_dict() for obj in self.root_objects],
            'all_objects': {obj_id: obj.to_dict() for obj_id, obj in self.all_objects.items()},
            'relationships': [rel.to_dict() for rel in self.relationships],
            'metadata': self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ObjectHierarchy':
        """Create from dictionary (JSON deserialization)."""
        # Reconstruct objects
        all_objects = {
            obj_id: DetectionWithRelationships.from_dict(obj_data)
            for obj_id, obj_data in data['all_objects'].items()
        }
        
        # Reconstruct root objects
        root_objects = [
            DetectionWithRelationships.from_dict(obj_data)
            for obj_data in data['root_objects']
        ]
        
        # Reconstruct relationships
        relationships = [
            Relationship.from_dict(rel_data)
            for rel_data in data['relationships']
        ]
        
        return cls(
            root_objects=root_objects,
            all_objects=all_objects,
            relationships=relationships,
            metadata=data.get('metadata', {})
        )


@dataclass
class RelationshipAnalysisResult:
    """Result of relationship analysis operation."""
    hierarchy: ObjectHierarchy
    analysis_metadata: Dict = field(default_factory=dict)
    processing_time: float = 0.0
    success: bool = True
    error_message: Optional[str] = None
    
    def __post_init__(self):
        """Initialize metadata if None."""
        if self.analysis_metadata is None:
            self.analysis_metadata = {}
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'hierarchy': self.hierarchy.to_dict(),
            'analysis_metadata': self.analysis_metadata,
            'processing_time': self.processing_time,
            'success': self.success,
            'error_message': self.error_message
        }


# Utility functions for working with detection data
def convert_detections_to_enhanced(detections: List[Dict]) -> List[DetectionWithRelationships]:
    """Convert standard detection dictionaries to enhanced format."""
    enhanced_detections = []
    
    for i, detection in enumerate(detections):
        # Generate unique ID
        bbox_hash = hash(tuple(detection['bbox']))
        object_id = f"obj_{i}_{abs(bbox_hash) % 10000}"
        
        enhanced = DetectionWithRelationships.from_detection(detection, object_id)
        enhanced_detections.append(enhanced)
    
    return enhanced_detections


def convert_enhanced_to_detections(enhanced_detections: List[DetectionWithRelationships]) -> List[Dict]:
    """Convert enhanced detections back to standard format."""
    standard_detections = []
    
    for enhanced in enhanced_detections:
        detection = {
            'bbox': enhanced.bbox,
            'confidence': enhanced.confidence,
            'class_name': enhanced.class_name,
            'class_id': enhanced.class_id
        }
        
        if enhanced.mask is not None:
            detection['mask'] = enhanced.mask
        
        # Add relationship fields to standard format
        detection['id'] = enhanced.id
        detection['parent_id'] = enhanced.parent_id
        detection['children_ids'] = enhanced.children_ids
        detection['relationship_confidence'] = enhanced.relationship_confidence
        
        standard_detections.append(detection)
    
    return standard_detections