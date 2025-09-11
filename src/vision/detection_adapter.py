"""
Adapter to convert YOLOE detection dictionaries to objects with attributes
for compatibility with the enhanced vision pipeline.
"""

class DetectionObject:
    """Wrapper to convert detection dict to object with attributes"""
    
    def __init__(self, detection_dict, object_id=None):
        """
        Convert YOLOE detection dictionary to object with attributes.
        
        Args:
            detection_dict: Dict with keys: bbox, class_name, confidence, etc.
            object_id: Optional ID for the object (will be auto-assigned if not provided)
        """
        # Map dictionary keys to expected attribute names
        self.bbox = detection_dict.get('bbox', [0, 0, 0, 0])
        self.yoloe_class = detection_dict.get('class_name', 'unknown')
        self.yoloe_confidence = detection_dict.get('confidence', 0.0)
        
        # Add ID (required by context analyzer)
        self.id = object_id if object_id is not None else detection_dict.get('id', 0)
        
        # Keep original dict data for reference
        self._original_dict = detection_dict
        
        # Add any other attributes that might be needed
        for key, value in detection_dict.items():
            if key not in ['bbox', 'class_name', 'confidence', 'id']:
                setattr(self, key, value)
    
    def __repr__(self):
        return f"DetectionObject(class={self.yoloe_class}, conf={self.yoloe_confidence:.2f})"


def convert_detections_to_objects(detection_list):
    """
    Convert list of detection dictionaries to objects with attributes.
    
    Args:
        detection_list: List of dicts from YOLOE detector
        
    Returns:
        List of DetectionObject instances
    """
    return [DetectionObject(det, object_id=i) for i, det in enumerate(detection_list)]