"""
Hierarchy builder for constructing parent-child relationships from spatial analysis.

*** IMPORTANT: This is NOT the UI grouping system ***

This module builds hierarchies from SPATIAL CONTAINMENT relationships only
(e.g., handle inside door). It does NOT create the categorical groups you see in 
the UI like "Cabinetry (7 items)".

For UI categorical grouping, see: web_app_cropped.py -> classify_objects() function

This module takes relationship scores and builds a coherent hierarchy,
handling conflicts, cycles, and depth limitations.
"""

import logging
from typing import List, Dict, Set, Tuple, Union, Optional
from collections import defaultdict, deque
from .models import DetectionWithRelationships, Relationship, RelationshipType, ObjectHierarchy

logger = logging.getLogger(__name__)


class HierarchyBuilder:
    """
    Builds hierarchical structures from relationship scores and detections.
    
    This class takes relationship analysis results and constructs a coherent
    parent-child hierarchy, handling edge cases like cycles, conflicts, and
    depth limitations.
    """
    
    def __init__(self, max_depth: int = 3, confidence_threshold: float = 0.5):
        """
        Initialize hierarchy builder.
        
        Args:
            max_depth: Maximum allowed hierarchy depth
            confidence_threshold: Minimum confidence for accepting relationships
        """
        self.max_depth = max_depth
        self.confidence_threshold = confidence_threshold
        
        logger.info(f"HierarchyBuilder initialized: max_depth={max_depth}, "
                   f"confidence_threshold={confidence_threshold}")
    
    def build_hierarchy(self, 
                       detections: List[Union[Dict, DetectionWithRelationships]],
                       relationship_scores: Dict[Tuple[str, str], float],
                       relationships: Optional[List[Relationship]] = None) -> ObjectHierarchy:
        """
        Build complete object hierarchy from detections and relationship scores.
        
        Args:
            detections: List of detection objects
            relationship_scores: Dictionary mapping (parent_id, child_id) to scores
            relationships: Optional list of Relationship objects
            
        Returns:
            ObjectHierarchy containing the complete hierarchical structure
        """
        logger.debug(f"Building hierarchy for {len(detections)} objects with "
                    f"{len(relationship_scores)} potential relationships")
        
        # Ensure enhanced format
        enhanced_detections = self._ensure_enhanced_format(detections)
        
        # Create object lookup
        object_lookup = {det.id: det for det in enhanced_detections}
        
        # Filter relationships by confidence
        filtered_scores = {
            (parent_id, child_id): score 
            for (parent_id, child_id), score in relationship_scores.items()
            if score >= self.confidence_threshold
        }
        
        logger.debug(f"Filtered to {len(filtered_scores)} relationships above confidence threshold")
        
        # Create relationships if not provided
        if relationships is None:
            relationships = self._create_relationships_from_scores(filtered_scores)
        
        # Apply relationships to detections
        updated_detections = self._apply_relationships(enhanced_detections, relationships)
        
        # Resolve conflicts and validate hierarchy
        validated_detections = self._validate_and_resolve_conflicts(updated_detections)
        
        # Enforce depth limits
        depth_limited_detections = self._enforce_depth_limits(validated_detections)
        
        # Find root objects
        root_objects = [det for det in depth_limited_detections if det.parent_id is None]
        
        # Create final object lookup
        final_object_lookup = {det.id: det for det in depth_limited_detections}
        
        # Create hierarchy object
        hierarchy = ObjectHierarchy(
            root_objects=root_objects,
            all_objects=final_object_lookup,
            relationships=relationships,
            metadata={
                'total_objects': len(depth_limited_detections),
                'root_objects_count': len(root_objects),
                'max_depth': self.get_max_depth(depth_limited_detections),
                'total_relationships': len([det for det in depth_limited_detections if det.parent_id]),
                'confidence_threshold_used': self.confidence_threshold
            }
        )
        
        logger.info(f"Built hierarchy: {len(root_objects)} roots, "
                   f"{hierarchy.get_max_depth()} max depth, "
                   f"{len([d for d in depth_limited_detections if d.parent_id])} relationships")
        
        return hierarchy
    
    def apply_relationships(self, 
                          detections: List[Union[Dict, DetectionWithRelationships]], 
                          relationships: List[Relationship]) -> List[DetectionWithRelationships]:
        """
        Apply relationship information to detection objects.
        
        Args:
            detections: List of detection objects
            relationships: List of relationships to apply
            
        Returns:
            Updated detection objects with relationship information
        """
        enhanced_detections = self._ensure_enhanced_format(detections)
        return self._apply_relationships(enhanced_detections, relationships)
    
    def _apply_relationships(self, 
                           detections: List[DetectionWithRelationships], 
                           relationships: List[Relationship]) -> List[DetectionWithRelationships]:
        """
        Apply relationships to detection objects.
        
        Args:
            detections: List of enhanced detection objects
            relationships: List of relationships to apply
            
        Returns:
            Updated detection objects with relationships applied
        """
        # Create lookup for detections
        detection_lookup = {det.id: det for det in detections}
        
        # Clear existing relationships
        for detection in detections:
            detection.parent_id = None
            detection.children_ids = []
            detection.sibling_ids = []
            detection.relationship_confidence = 0.0
        
        # Apply parent-child relationships
        for relationship in relationships:
            if relationship.relationship_type == RelationshipType.PARENT_CHILD:
                parent_id = relationship.source_id
                child_id = relationship.target_id
                
                parent = detection_lookup.get(parent_id)
                child = detection_lookup.get(child_id)
                
                if parent and child:
                    # Set parent-child relationship
                    child.parent_id = parent_id
                    child.relationship_confidence = relationship.confidence
                    
                    # Add child to parent's children list
                    if child_id not in parent.children_ids:
                        parent.children_ids.append(child_id)
                    
                    logger.debug(f"Applied relationship: {parent.class_name}({parent_id}) -> "
                               f"{child.class_name}({child_id}) [confidence: {relationship.confidence:.3f}]")
                else:
                    logger.warning(f"Could not apply relationship {parent_id} -> {child_id}: "
                                 f"parent_exists={parent is not None}, child_exists={child is not None}")
            
            elif relationship.relationship_type == RelationshipType.SIBLING:
                # Handle sibling relationships
                obj1 = detection_lookup.get(relationship.source_id)
                obj2 = detection_lookup.get(relationship.target_id)
                
                if obj1 and obj2:
                    if relationship.target_id not in obj1.sibling_ids:
                        obj1.sibling_ids.append(relationship.target_id)
                    if relationship.source_id not in obj2.sibling_ids:
                        obj2.sibling_ids.append(relationship.source_id)
        
        return detections
    
    def _validate_and_resolve_conflicts(self, 
                                      detections: List[DetectionWithRelationships]) -> List[DetectionWithRelationships]:
        """
        Validate hierarchy and resolve conflicts like cycles and multiple parents.
        
        Args:
            detections: List of detection objects with relationships
            
        Returns:
            List of detections with resolved conflicts
        """
        # Create lookup
        detection_lookup = {det.id: det for det in detections}
        
        # Detect and break cycles
        self._detect_and_break_cycles(detections, detection_lookup)
        
        # Resolve multiple parents (keep highest confidence)
        self._resolve_multiple_parents(detections, detection_lookup)
        
        # Ensure bidirectional consistency
        self._ensure_bidirectional_consistency(detections, detection_lookup)
        
        return detections
    
    def _detect_and_break_cycles(self, 
                                detections: List[DetectionWithRelationships],
                                detection_lookup: Dict[str, DetectionWithRelationships]):
        """
        Detect and break cycles in the hierarchy.
        
        Args:
            detections: List of detection objects
            detection_lookup: Dictionary for fast object lookup
        """
        cycles_broken = 0
        
        for detection in detections:
            if self._has_cycle(detection.id, detection_lookup):
                # Break cycle by removing the weakest relationship in the chain
                weakest_link = self._find_weakest_link_in_cycle(detection.id, detection_lookup)
                if weakest_link:
                    child_obj = detection_lookup[weakest_link]
                    old_parent_id = child_obj.parent_id
                    
                    # Remove the relationship
                    child_obj.parent_id = None
                    child_obj.relationship_confidence = 0.0
                    
                    # Remove from parent's children list
                    if old_parent_id and old_parent_id in detection_lookup:
                        parent_obj = detection_lookup[old_parent_id]
                        if weakest_link in parent_obj.children_ids:
                            parent_obj.children_ids.remove(weakest_link)
                    
                    cycles_broken += 1
                    logger.warning(f"Broke cycle by removing relationship: "
                                 f"{old_parent_id} -> {weakest_link}")
        
        if cycles_broken > 0:
            logger.info(f"Resolved {cycles_broken} cycles in hierarchy")
    
    def _has_cycle(self, start_id: str, detection_lookup: Dict[str, DetectionWithRelationships]) -> bool:
        """
        Check if there's a cycle starting from the given object.
        
        Args:
            start_id: ID of object to check for cycles
            detection_lookup: Dictionary for fast object lookup
            
        Returns:
            True if a cycle is detected
        """
        visited = set()
        current_id = start_id
        
        while current_id and current_id not in visited:
            visited.add(current_id)
            obj = detection_lookup.get(current_id)
            if obj:
                current_id = obj.parent_id
            else:
                break
        
        # If we ended up back at start or at a visited node, there's a cycle
        return current_id == start_id or current_id in visited
    
    def _find_weakest_link_in_cycle(self, start_id: str, 
                                   detection_lookup: Dict[str, DetectionWithRelationships]) -> Optional[str]:
        """
        Find the weakest relationship in a cycle to break.
        
        Args:
            start_id: ID of object in the cycle
            detection_lookup: Dictionary for fast object lookup
            
        Returns:
            ID of object with weakest parent relationship to break
        """
        cycle_objects = []
        current_id = start_id
        visited = set()
        
        # Trace the cycle
        while current_id and current_id not in visited:
            visited.add(current_id)
            obj = detection_lookup.get(current_id)
            if obj and obj.parent_id:
                cycle_objects.append(current_id)
                current_id = obj.parent_id
            else:
                break
        
        # Find object with lowest relationship confidence
        if cycle_objects:
            weakest_obj_id = min(cycle_objects, 
                                key=lambda obj_id: detection_lookup[obj_id].relationship_confidence)
            return weakest_obj_id
        
        return None
    
    def _resolve_multiple_parents(self, 
                                detections: List[DetectionWithRelationships],
                                detection_lookup: Dict[str, DetectionWithRelationships]):
        """
        Resolve cases where an object has multiple potential parents.
        
        Args:
            detections: List of detection objects
            detection_lookup: Dictionary for fast object lookup
        """
        # This is handled implicitly by only keeping the last applied relationship
        # In future versions, we could implement more sophisticated resolution
        # based on confidence scores or spatial analysis
        
        conflicts_resolved = 0
        
        # Check for any remaining multiple parent issues
        parent_counts = defaultdict(list)
        for detection in detections:
            if detection.parent_id:
                parent_counts[detection.id].append(detection.parent_id)
        
        # Log any remaining conflicts (shouldn't happen with current implementation)
        for child_id, parents in parent_counts.items():
            if len(parents) > 1:
                logger.warning(f"Object {child_id} has multiple parents: {parents}")
                conflicts_resolved += 1
        
        if conflicts_resolved > 0:
            logger.info(f"Detected {conflicts_resolved} multiple parent conflicts")
    
    def _ensure_bidirectional_consistency(self, 
                                        detections: List[DetectionWithRelationships],
                                        detection_lookup: Dict[str, DetectionWithRelationships]):
        """
        Ensure parent-child relationships are consistent in both directions.
        
        Args:
            detections: List of detection objects
            detection_lookup: Dictionary for fast object lookup
        """
        inconsistencies_fixed = 0
        
        for detection in detections:
            if detection.parent_id:
                parent = detection_lookup.get(detection.parent_id)
                if parent:
                    # Ensure child is in parent's children list
                    if detection.id not in parent.children_ids:
                        parent.children_ids.append(detection.id)
                        inconsistencies_fixed += 1
                else:
                    # Parent doesn't exist, remove the relationship
                    detection.parent_id = None
                    detection.relationship_confidence = 0.0
                    inconsistencies_fixed += 1
        
        # Check reverse direction
        for detection in detections:
            for child_id in detection.children_ids[:]:  # Use slice to modify during iteration
                child = detection_lookup.get(child_id)
                if child:
                    if child.parent_id != detection.id:
                        # Child doesn't point back to this parent
                        detection.children_ids.remove(child_id)
                        inconsistencies_fixed += 1
                else:
                    # Child doesn't exist
                    detection.children_ids.remove(child_id)
                    inconsistencies_fixed += 1
        
        if inconsistencies_fixed > 0:
            logger.info(f"Fixed {inconsistencies_fixed} bidirectional inconsistencies")
    
    def _enforce_depth_limits(self, 
                            detections: List[DetectionWithRelationships]) -> List[DetectionWithRelationships]:
        """
        Enforce maximum hierarchy depth by breaking deep relationships.
        
        Args:
            detections: List of detection objects
            
        Returns:
            List of detections with depth limits enforced
        """
        detection_lookup = {det.id: det for det in detections}
        depth_violations_fixed = 0
        
        for detection in detections:
            depth = self.calculate_depth(detection.id, detection_lookup)
            if depth > self.max_depth:
                # Find the relationship to break to get under max depth
                self._break_chain_at_depth(detection.id, detection_lookup, self.max_depth)
                depth_violations_fixed += 1
        
        if depth_violations_fixed > 0:
            logger.info(f"Fixed {depth_violations_fixed} depth violations")
        
        return detections
    
    def _break_chain_at_depth(self, 
                             object_id: str, 
                             detection_lookup: Dict[str, DetectionWithRelationships], 
                             max_depth: int):
        """
        Break the parent chain at the specified depth.
        
        Args:
            object_id: ID of object to limit depth for
            detection_lookup: Dictionary for fast object lookup
            max_depth: Maximum allowed depth
        """
        # Trace path to root
        path = []
        current_id = object_id
        while current_id and len(path) < max_depth * 2:  # Safety limit
            path.append(current_id)
            obj = detection_lookup.get(current_id)
            if obj and obj.parent_id:
                current_id = obj.parent_id
            else:
                break
        
        # If path is longer than max_depth, break at max_depth
        if len(path) > max_depth:
            # Object at position max_depth should have no parent
            object_at_limit = detection_lookup.get(path[max_depth - 1])
            if object_at_limit and object_at_limit.parent_id:
                old_parent_id = object_at_limit.parent_id
                
                # Remove parent relationship
                object_at_limit.parent_id = None
                object_at_limit.relationship_confidence = 0.0
                
                # Remove from old parent's children list
                old_parent = detection_lookup.get(old_parent_id)
                if old_parent and object_at_limit.id in old_parent.children_ids:
                    old_parent.children_ids.remove(object_at_limit.id)
                
                logger.debug(f"Broke chain at depth {max_depth}: removed {old_parent_id} -> {object_at_limit.id}")
    
    def calculate_depth(self, object_id: str, 
                       detection_lookup: Dict[str, DetectionWithRelationships], 
                       visited: Optional[Set[str]] = None) -> int:
        """
        Calculate depth of object in hierarchy.
        
        Args:
            object_id: ID of object to calculate depth for
            detection_lookup: Dictionary for fast object lookup
            visited: Set of visited objects (for cycle detection)
            
        Returns:
            Depth of object (1 for root objects)
        """
        if visited is None:
            visited = set()
        
        if object_id in visited:
            return 0  # Cycle detected
        
        visited.add(object_id)
        obj = detection_lookup.get(object_id)
        
        if not obj or not obj.parent_id:
            return 1  # Root object
        
        return 1 + self.calculate_depth(obj.parent_id, detection_lookup, visited)
    
    def get_max_depth(self, detections: List[DetectionWithRelationships]) -> int:
        """
        Get maximum depth in the hierarchy.
        
        Args:
            detections: List of detection objects
            
        Returns:
            Maximum depth found
        """
        if not detections:
            return 0
        
        detection_lookup = {det.id: det for det in detections}
        return max(self.calculate_depth(det.id, detection_lookup) for det in detections)
    
    def _create_relationships_from_scores(self, 
                                        scores: Dict[Tuple[str, str], float]) -> List[Relationship]:
        """
        Create Relationship objects from score dictionary.
        
        Args:
            scores: Dictionary mapping (parent_id, child_id) to confidence scores
            
        Returns:
            List of Relationship objects
        """
        relationships = []
        
        for (parent_id, child_id), confidence in scores.items():
            relationship = Relationship(
                source_id=parent_id,
                target_id=child_id,
                relationship_type=RelationshipType.PARENT_CHILD,
                confidence=confidence,
                evidence={'spatial_analysis': confidence}
            )
            relationships.append(relationship)
        
        return relationships
    
    def _ensure_enhanced_format(self, 
                              detections: List[Union[Dict, DetectionWithRelationships]]) -> List[DetectionWithRelationships]:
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
    
    def get_hierarchy_summary(self, hierarchy: ObjectHierarchy) -> Dict:
        """
        Generate summary statistics for a hierarchy.
        
        Args:
            hierarchy: ObjectHierarchy to summarize
            
        Returns:
            Dictionary with hierarchy statistics
        """
        summary = {
            'total_objects': len(hierarchy.all_objects),
            'root_objects': len(hierarchy.root_objects),
            'max_depth': hierarchy.get_max_depth(),
            'total_relationships': len(hierarchy.relationships),
            'objects_with_parents': len([obj for obj in hierarchy.all_objects.values() if obj.parent_id]),
            'objects_with_children': len([obj for obj in hierarchy.all_objects.values() if obj.children_ids]),
            'average_children_per_parent': 0,
            'depth_distribution': {}
        }
        
        # Calculate average children per parent
        parents_with_children = [obj for obj in hierarchy.all_objects.values() if obj.children_ids]
        if parents_with_children:
            total_children = sum(len(obj.children_ids) for obj in parents_with_children)
            summary['average_children_per_parent'] = total_children / len(parents_with_children)
        
        # Calculate depth distribution
        depth_counts = defaultdict(int)
        for obj in hierarchy.all_objects.values():
            depth = hierarchy.get_depth(obj.id)
            depth_counts[depth] += 1
        summary['depth_distribution'] = dict(depth_counts)
        
        return summary