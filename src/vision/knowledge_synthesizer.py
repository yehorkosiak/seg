"""
Knowledge Synthesizer - Merges YOLOE and Vision API knowledge intelligently
"""

import logging
from typing import List, Dict, Any, Optional
import numpy as np
from dataclasses import asdict

logger = logging.getLogger(__name__)


class KnowledgeSynthesizer:
    """
    Synthesizes knowledge from multiple sources:
    - YOLOE detection results
    - GPT Vision API analysis
    - Scene context understanding
    
    Resolves conflicts and builds a comprehensive understanding.
    """
    
    def __init__(self, config):
        self.config = config
        self.confidence_weights = {
            'yoloe': 0.4,
            'vision': 0.5,
            'context': 0.1
        }
        
    def merge_knowledge(self, objects: List[Any], scene_context: Optional[Dict], 
                       model_info: Dict) -> Dict[str, Any]:
        """
        Merge all knowledge sources into final results
        
        Args:
            objects: List of EnhancedObject instances
            scene_context: Scene-level understanding
            model_info: YOLOE model information
            
        Returns:
            Comprehensive results with synthesized knowledge
        """
        logger.info("Synthesizing knowledge from all sources...")
        
        # Process each object
        final_objects = []
        relationships = []
        
        for obj in objects:
            # Synthesize object information
            synthesized = self._synthesize_object(obj, scene_context)
            final_objects.append(synthesized)
            
            # Extract relationships
            if obj.relationships:
                relationships.extend(obj.relationships)
        
        # Build scene graph
        scene_graph = self._build_scene_graph(final_objects, relationships, scene_context)
        
        # Calculate overall confidence metrics
        metrics = self._calculate_metrics(final_objects)
        
        # Generate insights
        insights = self._generate_insights(final_objects, scene_context, metrics)
        
        return {
            'objects': final_objects,
            'scene_context': scene_context,
            'scene_graph': scene_graph,
            'relationships': list(set(relationships)),  # Deduplicate
            'metrics': metrics,
            'insights': insights,
            'model_info': model_info
        }
    
    def _synthesize_object(self, obj: Any, scene_context: Optional[Dict]) -> Dict[str, Any]:
        """Synthesize information for a single object"""
        # Start with basic info
        result = {
            'id': obj.id,
            'bbox': obj.bbox,
            'yoloe_class': obj.yoloe_class,
            'yoloe_confidence': obj.yoloe_confidence,
            'original_yoloe_index': getattr(obj, 'original_yoloe_index', None)  # CRITICAL: Preserve for web app mapping
        }
        
        # Determine final name
        if obj.context_based_name:
            result['final_name'] = obj.context_based_name
            result['name_source'] = 'vision_context'
        elif obj.vision_description:
            # Extract name from vision description
            result['final_name'] = self._extract_name_from_description(obj.vision_description)
            result['name_source'] = 'vision'
        else:
            result['final_name'] = obj.yoloe_class
            result['name_source'] = 'yoloe'
        
        # Calculate combined confidence
        result['combined_confidence'] = self._calculate_combined_confidence(obj)
        
        # Add descriptions
        result['descriptions'] = {
            'yoloe': obj.yoloe_class,
            'vision': obj.vision_description,
            'context_enhanced': self._enhance_with_context(obj, scene_context)
        }
        
        # Add category from vision analysis
        result['category'] = getattr(obj, 'category', 'Object')
        
        # Add attributes
        result['attributes'] = self._extract_attributes(obj)
        
        # Add spatial info
        if scene_context and scene_context.get('spatial_regions'):
            for region, obj_ids in scene_context['spatial_regions'].items():
                if obj.id in obj_ids:
                    result['spatial_region'] = region
                    result['nearby_objects'] = [oid for oid in obj_ids if oid != obj.id]
                    break
        
        return result
    
    def _calculate_combined_confidence(self, obj: Any) -> float:
        """Calculate weighted confidence from all sources"""
        total_weight = 0
        weighted_sum = 0
        
        # YOLOE confidence
        if obj.yoloe_confidence is not None:
            weighted_sum += obj.yoloe_confidence * self.confidence_weights['yoloe']
            total_weight += self.confidence_weights['yoloe']
        
        # Vision confidence
        if obj.vision_confidence is not None:
            weighted_sum += obj.vision_confidence * self.confidence_weights['vision']
            total_weight += self.confidence_weights['vision']
        
        # Context bonus
        if obj.context_based_name:
            weighted_sum += 0.9 * self.confidence_weights['context']
            total_weight += self.confidence_weights['context']
        
        return weighted_sum / total_weight if total_weight > 0 else obj.yoloe_confidence
    
    def _extract_name_from_description(self, description: str) -> str:
        """Extract object name from vision description"""
        if not description:
            return "unknown"
        
        # Look for patterns like "This is a..." or "The object is..."
        patterns = [
            "this is a ", "this is an ",
            "the object is a ", "the object is an ",
            "appears to be a ", "appears to be an ",
            "looks like a ", "looks like an "
        ]
        
        desc_lower = description.lower()
        for pattern in patterns:
            if pattern in desc_lower:
                # Extract the word after the pattern
                start = desc_lower.index(pattern) + len(pattern)
                words = desc_lower[start:].split()
                if words:
                    return words[0].rstrip('.,;:')
        
        # Fallback: use first noun-like word
        words = description.split()[:5]  # Check first 5 words
        for word in words:
            if len(word) > 3 and word[0].islower():
                return word.rstrip('.,;:')
        
        return "object"
    
    def _enhance_with_context(self, obj: Any, scene_context: Optional[Dict]) -> str:
        """Enhance object description with scene context"""
        if not scene_context:
            return obj.vision_description or obj.yoloe_class
        
        enhanced = []
        
        # Add scene type context
        if scene_context.get('scene_type'):
            enhanced.append(f"In {scene_context['scene_type']}")
        
        # Add spatial context
        if hasattr(obj, 'spatial_region'):
            enhanced.append(f"located in {obj.spatial_region}")
        
        # Add relationship context
        if obj.relationships:
            enhanced.append(f"Related to: {'; '.join(obj.relationships[:2])}")
        
        # Combine with original description
        base_desc = obj.vision_description or f"{obj.yoloe_class}"
        if enhanced:
            return f"{base_desc} ({', '.join(enhanced)})"
        
        return base_desc
    
    def _extract_attributes(self, obj: Any) -> Dict[str, Any]:
        """Extract attributes from vision description"""
        attributes = {
            'color': None,
            'material': None,
            'state': None,
            'brand': None,
            'size': None
        }
        
        if not obj.vision_description:
            return attributes
        
        desc_lower = obj.vision_description.lower()
        
        # Extract colors
        colors = ['white', 'black', 'silver', 'gray', 'red', 'blue', 'green', 
                 'yellow', 'brown', 'wooden', 'metallic', 'stainless']
        for color in colors:
            if color in desc_lower:
                attributes['color'] = color
                break
        
        # Extract materials
        materials = ['metal', 'plastic', 'wood', 'glass', 'ceramic', 'stainless steel']
        for material in materials:
            if material in desc_lower:
                attributes['material'] = material
                break
        
        # Extract states
        states = ['on', 'off', 'open', 'closed', 'running', 'empty', 'full']
        for state in states:
            if state in desc_lower:
                attributes['state'] = state
                break
        
        # Extract brand names (simple pattern matching)
        if 'brand:' in desc_lower or 'model:' in desc_lower:
            parts = desc_lower.split()
            for i, part in enumerate(parts):
                if part in ['brand:', 'model:'] and i + 1 < len(parts):
                    attributes['brand'] = parts[i + 1].rstrip('.,;:')
        
        # Calculate size category
        area = (obj.bbox[2] - obj.bbox[0]) * (obj.bbox[3] - obj.bbox[1])
        if area < 5000:
            attributes['size'] = 'small'
        elif area < 20000:
            attributes['size'] = 'medium'
        else:
            attributes['size'] = 'large'
        
        return attributes
    
    def _build_scene_graph(self, objects: List[Dict], relationships: List[str], 
                          scene_context: Optional[Dict]) -> Dict[str, Any]:
        """Build a scene graph representing object relationships"""
        graph = {
            'nodes': [],
            'edges': [],
            'clusters': {}
        }
        
        # Add nodes for each object
        for obj in objects:
            node = {
                'id': obj['id'],
                'label': obj['final_name'],
                'confidence': obj['combined_confidence'],
                'region': obj.get('spatial_region', 'unknown')
            }
            graph['nodes'].append(node)
        
        # Parse relationships to create edges
        for rel in relationships:
            # Simple parsing - look for object references
            words = rel.lower().split()
            obj_refs = []
            for word in words:
                if '#' in word:
                    try:
                        obj_id = int(word.strip('#')) - 1
                        obj_refs.append(obj_id)
                    except:
                        pass
            
            # Create edges between referenced objects
            if len(obj_refs) >= 2:
                for i in range(len(obj_refs) - 1):
                    graph['edges'].append({
                        'from': obj_refs[i],
                        'to': obj_refs[i + 1],
                        'relationship': rel
                    })
        
        # Create spatial clusters
        if scene_context and scene_context.get('spatial_regions'):
            for region, obj_ids in scene_context['spatial_regions'].items():
                graph['clusters'][region] = obj_ids
        
        return graph
    
    def _calculate_metrics(self, objects: List[Dict]) -> Dict[str, Any]:
        """Calculate overall metrics"""
        metrics = {
            'total_objects': len(objects),
            'vision_enhanced': 0,
            'high_confidence': 0,
            'low_confidence': 0,
            'avg_confidence': 0,
            'name_sources': {'yoloe': 0, 'vision': 0, 'vision_context': 0}
        }
        
        if not objects:
            return metrics
        
        confidences = []
        for obj in objects:
            conf = obj['combined_confidence']
            confidences.append(conf)
            
            if obj['descriptions'].get('vision'):
                metrics['vision_enhanced'] += 1
            
            if conf > 0.8:
                metrics['high_confidence'] += 1
            elif conf < 0.5:
                metrics['low_confidence'] += 1
            
            metrics['name_sources'][obj.get('name_source', 'yoloe')] += 1
        
        metrics['avg_confidence'] = np.mean(confidences)
        
        return metrics
    
    def _generate_insights(self, objects: List[Dict], scene_context: Optional[Dict], 
                          metrics: Dict) -> List[str]:
        """Generate insights from the analysis"""
        insights = []
        
        # Scene-level insights
        if scene_context:
            if scene_context.get('scene_type'):
                insights.append(f"Scene identified as: {scene_context['scene_type']}")
            
            if scene_context.get('activity'):
                insights.append(f"Primary activity: {scene_context['activity']}")
        
        # Object-level insights
        if metrics['vision_enhanced'] > 0:
            pct = (metrics['vision_enhanced'] / metrics['total_objects']) * 100
            insights.append(f"{pct:.0f}% of objects enhanced with Vision API")
        
        if metrics['low_confidence'] > metrics['total_objects'] * 0.3:
            insights.append("Many objects have low confidence - consider better lighting or closer view")
        
        if metrics['high_confidence'] > metrics['total_objects'] * 0.7:
            insights.append("High overall detection confidence - results are reliable")
        
        # Spatial insights
        if scene_context and scene_context.get('spatial_regions'):
            regions = scene_context['spatial_regions']
            densest_region = max(regions.items(), key=lambda x: len(x[1]))
            insights.append(f"Highest object density in {densest_region[0]} region")
        
        # Cost optimization insight
        if metrics['vision_enhanced'] > 0:
            traditional_calls = metrics['total_objects'] + 1
            actual_calls = metrics.get('api_calls', metrics['vision_enhanced'])
            if actual_calls < traditional_calls:
                savings = ((traditional_calls - actual_calls) / traditional_calls) * 100
                insights.append(f"API call optimization: {savings:.0f}% reduction vs traditional approach")
        
        return insights