"""
Standardized Vision API Prompt Templates

Centralizes all GPT Vision prompting to ensure consistency, proper formatting,
and reliable response parsing across all analyzers.
"""
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class VisionPromptTemplates:
    """Unified prompt template system for GPT Vision API consistency"""
    
    @staticmethod
    def build_scene_analysis_prompt(num_objects: int) -> str:
        """Build standardized scene analysis prompt with consistent response format"""
        return f"""Analyze this scene with {num_objects} detected objects (marked with colored boxes).

Provide analysis in EXACTLY this format (use this exact structure):

SCENE_TYPE: [single word scene type - kitchen/living_room/office/bedroom/bathroom/etc]

DESCRIPTION: [2-3 sentence description of the overall scene and layout]

ACTIVITY: [primary activity - cooking/relaxing/working/sleeping/etc]

KEY_REGIONS: [comma-separated functional areas - counter_area,sink_area,etc]

OBJECT_RELATIONSHIPS: [brief description of how objects relate spatially]

CONTEXT_CLUES: [environmental details that help identify objects]

CRITICAL: Use EXACTLY the format above with underscores in labels (SCENE_TYPE not SCENE TYPE). 
Keep descriptions concise and factual. This format is required for automated parsing."""

    @staticmethod
    def build_batch_analysis_prompt(
        batch_objects: List[Any], 
        scene_context: Dict[str, Any], 
        batch_idx: int,
        use_clean_analysis: bool = True
    ) -> str:
        """Build standardized batch analysis prompt with strict response formatting"""
        
        batch_size = len(batch_objects)
        scene_type = scene_context.get('scene_type', 'indoor space')
        scene_desc = scene_context.get('description', 'General indoor environment')
        activity = scene_context.get('activity', 'various activities')
        
        # Ensure consistent scene context formatting
        formatted_context = VisionPromptTemplates._format_scene_context(scene_context)
        
        analysis_type = "PROGRESSIVE CLEAN ANALYSIS" if use_clean_analysis else "GRID ANALYSIS"
        image_description = VisionPromptTemplates._get_image_description(use_clean_analysis, batch_size)
        
        prompt = f"""You are analyzing {batch_size} objects from a {scene_type} using {analysis_type} (Batch {batch_idx + 1}).

{formatted_context}

{image_description}

ANALYSIS APPROACH:
For each object in this batch:
1. Examine the object crop for detailed visual characteristics
2. Consider where this object would logically appear in the scene
3. Use scene context for accurate identification

RESPONSE FORMAT (MANDATORY - FOLLOW EXACTLY):
Object 1: [concise identification - max 4 words]
Object 2: [concise identification - max 4 words]
...
Object {batch_size}: [concise identification - max 4 words]

CRITICAL RESPONSE REQUIREMENTS:
✅ Use EXACTLY the format "Object N: [identification]"  
✅ Keep identifications under 4 words (e.g. "Air fryer", "Kitchen sink")
✅ NO additional text, explanations, or formatting
✅ NO bold (**), italics, brackets, or special characters
✅ NO sentences, descriptions, or extra words - just object names
✅ NO section headers like "### PROGRESSIVE BATCH ANALYSIS"
✅ NO context explanations or additional paragraphs

EXAMPLES OF CORRECT FORMAT:
Object 1: Air fryer
Object 2: Kitchen sink
Object 3: Floor mat

EXAMPLES OF WRONG FORMAT (DO NOT USE):
❌ "**Object 1:** It appears to be a **black silicone spatula**"
❌ "### PROGRESSIVE BATCH ANALYSIS"
❌ "Object 1: Air fryer (compact appliance for cooking)"
❌ "The first object appears to be..."

REMEMBER: Your response must contain EXACTLY {batch_size} lines and nothing else!

IDENTIFICATION FOCUS:
{VisionPromptTemplates._get_identification_guidelines(scene_type)}

CRITICAL: Your response must contain EXACTLY {batch_size} lines in the format "Object N: [name]". Nothing else."""
        
        return prompt
    
    @staticmethod
    def _format_scene_context(scene_context: Dict[str, Any]) -> str:
        """Format scene context consistently for batch prompts"""
        scene_type = scene_context.get('scene_type', 'indoor space')
        description = scene_context.get('description', 'General indoor environment')
        activity = scene_context.get('activity', 'various activities')
        
        return f"""SCENE CONTEXT:
- Scene Type: {scene_type}
- Description: {description}
- Primary Activity: {activity}"""
    
    @staticmethod
    def _get_image_description(use_clean_analysis: bool, batch_size: int) -> str:
        """Get consistent image description for prompts"""
        if use_clean_analysis:
            return f"""PROGRESSIVE BATCH ANALYSIS:
IMAGE 1 (CLEAN SCENE): Shows the complete scene without distractions
IMAGE 2 (OBJECT BATCH): Shows {batch_size} objects cropped for focused examination (numbered 1-{batch_size})"""
        else:
            return f"""GRID ANALYSIS:
IMAGE 1 (SCENE): Full scene with spatial context and relationships
IMAGE 2 (GRID): {batch_size} object crops arranged in grid format (numbered 1-{batch_size})"""
    
    @staticmethod
    def _get_identification_guidelines(scene_type: str) -> str:
        """Get scene-specific identification guidelines"""
        
        guidelines = {
            'kitchen': """- Distinguish carefully between similar appliances:
  * Air fryers: compact, basket design, typically black/silver
  * Coffee makers: glass carafe, brewing mechanism, different profile
  * Toaster ovens: glass front door, heating elements visible
  * Dishwashers: large built-in units with handles
  * Floor mats: flat, textured, on ground level
- Use spatial context: counter vs floor vs built-in positioning
- Look for distinctive features like glass doors, baskets, handles""",
            
            'living_room': """- Focus on furniture vs decorative items:
  * Sofas/chairs: seating furniture with cushions
  * Tables: flat surfaces for placement
  * Electronics: screens, speakers, remote controls
  * Decor: plants, artwork, lamps
- Consider typical living room object relationships""",
            
            'bedroom': """- Distinguish furniture types:
  * Bed: sleeping furniture with mattress/pillows
  * Dressers: storage furniture with drawers
  * Nightstands: small tables beside bed
  * Lamps: lighting fixtures
- Focus on sleep and storage related items""",
            
            'office': """- Identify work-related items:
  * Desk: work surface furniture
  * Computer: monitor, keyboard, mouse
  * Chair: seating for work
  * Storage: filing cabinets, shelves
- Consider workflow and productivity tools"""
        }
        
        return guidelines.get(scene_type, """- Be specific about object types and functions
- Consider typical indoor object categories
- Use spatial context for disambiguation
- Focus on primary identifying features""")
    
    @staticmethod
    def validate_scene_context(scene_context: Dict[str, Any]) -> bool:
        """Validate scene context has required fields in correct format"""
        required_fields = ['scene_type', 'description', 'activity']
        
        for field in required_fields:
            if field not in scene_context or not scene_context[field]:
                logger.warning(f"Scene context missing required field: {field}")
                return False
                
        # Validate scene_type is single word/underscore format
        scene_type = scene_context['scene_type']
        if not scene_type or ' ' in scene_type.replace('_', ''):
            logger.warning(f"Scene type format invalid: {scene_type}")
            return False
            
        return True
    
    @staticmethod
    def create_fallback_scene_context(objects: List[Any] = None) -> Dict[str, Any]:
        """Create standardized fallback scene context"""
        return {
            'scene_type': 'indoor_space',
            'description': 'General indoor environment with various objects and furniture',
            'activity': 'general_living',
            'key_regions': 'main_area',
            'object_relationships': 'Objects arranged in typical indoor layout',
            'context_clues': 'Indoor lighting and furniture placement'
        }

class SceneContextParser:
    """Robust parser for scene analysis responses with standardized output"""
    
    @staticmethod
    def parse_scene_response(response: str) -> Dict[str, Any]:
        """Parse scene analysis response with robust fallback strategies"""
        logger.info(f"🔍 PARSING SCENE RESPONSE: {len(response)} characters")
        
        # Strategy 1: Parse standardized format
        context = SceneContextParser._parse_standardized_format(response)
        if VisionPromptTemplates.validate_scene_context(context):
            logger.info("✅ SCENE PARSING: Standardized format successful")
            return context
            
        # Strategy 2: Parse flexible keywords
        context = SceneContextParser._parse_flexible_keywords(response)
        if VisionPromptTemplates.validate_scene_context(context):
            logger.info("✅ SCENE PARSING: Flexible keywords successful") 
            return context
            
        # Strategy 3: Content analysis fallback
        context = SceneContextParser._analyze_response_content(response)
        if VisionPromptTemplates.validate_scene_context(context):
            logger.info("✅ SCENE PARSING: Content analysis successful")
            return context
            
        # Strategy 4: Emergency fallback
        logger.warning("⚠️ SCENE PARSING: Using emergency fallback context")
        return VisionPromptTemplates.create_fallback_scene_context()
    
    @staticmethod
    def _parse_standardized_format(response: str) -> Dict[str, Any]:
        """Parse standardized SCENE_TYPE: format responses"""
        context = {}
        
        # Look for standardized format with underscores
        patterns = {
            'scene_type': r'SCENE_TYPE:\s*([^\n\r]+)',
            'description': r'DESCRIPTION:\s*([^\n\r]+(?:\n[^A-Z][^\n\r]*)*)',
            'activity': r'ACTIVITY:\s*([^\n\r]+)',
            'key_regions': r'KEY_REGIONS:\s*([^\n\r]+)',
            'object_relationships': r'OBJECT_RELATIONSHIPS:\s*([^\n\r]+(?:\n[^A-Z][^\n\r]*)*)',
            'context_clues': r'CONTEXT_CLUES:\s*([^\n\r]+(?:\n[^A-Z][^\n\r]*)*)'
        }
        
        import re
        for key, pattern in patterns.items():
            match = re.search(pattern, response, re.IGNORECASE | re.MULTILINE)
            if match:
                value = match.group(1).strip()
                # Clean up formatting
                value = re.sub(r'\*+', '', value)  # Remove markdown bold
                value = re.sub(r'\s+', ' ', value)  # Normalize whitespace
                context[key] = value
        
        return context
    
    @staticmethod
    def _parse_flexible_keywords(response: str) -> Dict[str, Any]:
        """Parse responses with flexible keyword matching"""
        import re
        context = {}
        
        # Flexible patterns for common variations
        flexible_patterns = [
            # Scene type patterns
            (r'(?:scene\s*type|type\s*of\s*scene|space)[:\s]*([a-zA-Z_]+)', 'scene_type'),
            (r'(?:kitchen|living.room|bedroom|bathroom|office|garage)', 'scene_type'),
            
            # Description patterns  
            (r'(?:description|scene|space|environment)[:\s]*([^.!?]*[.!?](?:[^.!?]*[.!?])?)', 'description'),
            
            # Activity patterns
            (r'(?:activity|purpose|function|used?\s+for)[:\s]*([^\n\r.!?]*)', 'activity'),
        ]
        
        for pattern, field in flexible_patterns:
            if field not in context:  # Don't override found values
                match = re.search(pattern, response, re.IGNORECASE)
                if match:
                    value = match.group(1).strip()
                    value = re.sub(r'\*+', '', value)  # Remove markdown
                    value = re.sub(r'\s+', ' ', value)  # Normalize whitespace
                    if len(value) > 3:  # Ensure meaningful content
                        context[field] = value
        
        return context
    
    @staticmethod
    def _analyze_response_content(response: str) -> Dict[str, Any]:
        """Analyze response content to infer scene context"""
        context = {}
        response_lower = response.lower()
        
        # Scene type inference from keywords
        scene_keywords = {
            'kitchen': ['kitchen', 'cooking', 'stove', 'sink', 'refrigerator', 'dishwasher'],
            'living_room': ['living', 'sofa', 'couch', 'television', 'coffee_table'],
            'bedroom': ['bedroom', 'bed', 'pillow', 'dresser', 'nightstand'],
            'bathroom': ['bathroom', 'toilet', 'shower', 'bathtub', 'mirror'],
            'office': ['office', 'desk', 'computer', 'chair', 'keyboard']
        }
        
        for scene_type, keywords in scene_keywords.items():
            if sum(1 for kw in keywords if kw in response_lower) >= 2:
                context['scene_type'] = scene_type
                context['activity'] = {
                    'kitchen': 'cooking and food preparation',
                    'living_room': 'relaxation and entertainment', 
                    'bedroom': 'sleeping and rest',
                    'bathroom': 'personal hygiene',
                    'office': 'work and productivity'
                }.get(scene_type, 'general activities')
                break
        
        # Extract description from first substantial sentence
        import re
        sentences = re.split(r'[.!?]+', response)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 20 and not sentence.startswith(('SCENE', 'DESCRIPTION', 'ACTIVITY')):
                context['description'] = sentence
                break
                
        return context