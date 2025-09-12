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
1. FIND the cropped object in the clean scene image first
2. Note its spatial relationships (what it's sitting on, next to, under, etc.)
3. Use both the crop details AND scene positioning to identify what it is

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
            'kitchen': """- Pay SPECIAL ATTENTION to what objects are sitting ON TOP OF other objects
- Consider spatial relationships: items resting on appliances may be cookware, not appliances themselves
- Distinguish carefully between similar appliances:
  * Air fryers: compact, basket design, typically black/silver
  * Coffee makers: glass carafe, brewing mechanism, different profile
  * Toaster ovens: glass front door, heating elements visible
  * Baking trays/pans: flat, dark, often sitting ON TOP OF toaster ovens or counters
  * Dishwashers: large built-in units with handles
  * Floor mats: flat, textured, on ground level
- Use spatial context: counter vs floor vs built-in positioning vs sitting on other objects
- Look for distinctive features like glass doors, baskets, handles, flat surfaces""",
            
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

    @staticmethod
    def build_context_free_batch_prompt(batch_objects: List[Any], batch_idx: int) -> str:
        """Build context-free batch analysis prompt that eliminates scene bias"""
        
        batch_size = len(batch_objects)
        
        prompt = f"""TASK: Identify {batch_size} objects by analyzing their visual characteristics (Batch {batch_idx + 1}).

IMAGES:
- IMAGE 1 (FULL SCENE): Complete view for spatial reference and object location
- IMAGE 2 (OBJECT CROPS): {batch_size} objects cropped for focused examination (numbered 1-{batch_size})

ANALYSIS APPROACH:
For each object in this batch:
1. LOCATE the cropped object in the full scene image
2. EXAMINE its physical characteristics: shape, material, size, connectors, edges, texture, function indicators
3. IDENTIFY what it actually is based on VISUAL EVIDENCE, not assumptions about location or surroundings

IDENTIFICATION PRINCIPLES:
🔍 VISUAL CHARACTERISTICS FIRST:
- Material: metal, plastic, rubber, fabric, ceramic, glass, wood
- Shape: flat, cylindrical, rectangular, curved, flexible, rigid
- Function indicators: connectors, plugs, handles, buttons, ports, heating elements, screens
- Size and proportions relative to surroundings
- Color, texture patterns, surface finish

🚫 AVOID LOCATION BIAS:
- Don't assume objects are related to their surroundings (cables in kitchen ≠ cooking equipment)
- Base identification on what you SEE, not where you see it
- Consider that any type of object can appear in any room
- Look for actual object characteristics, not environmental expectations

COMMON OBJECT CATEGORIES:
• Electronics: cables, chargers, devices, power strips, adapters, wires
• Kitchen: appliances, cookware, utensils, food containers
• Cleaning: supplies, sponges, cloths, brushes, bottles
• Household: decorative items, storage containers, tools, furniture
• Personal: items, accessories, books, technology

RESPONSE FORMAT (MANDATORY):
Object 1: [concise identification - max 4 words]
Object 2: [concise identification - max 4 words]
{'Object 3: [concise identification - max 4 words]' if batch_size > 2 else ''}
{'Object 4: [concise identification - max 4 words]' if batch_size > 3 else ''}
{'Object 5: [concise identification - max 4 words]' if batch_size > 4 else ''}
{'Object 6: [concise identification - max 4 words]' if batch_size > 5 else ''}

CRITICAL REQUIREMENTS:
✅ Use EXACTLY the format "Object N: [identification]"  
✅ Keep identifications under 4 words (e.g. "Power cable", "Stainless steel sink", "Fabric cleaning cloth")
✅ NO additional text, explanations, or formatting beyond the required lines
✅ NO bold (**), italics, brackets, or special characters
✅ Base identification on VISUAL CHARACTERISTICS, not location assumptions

VISUAL IDENTIFICATION EXAMPLES:
✅ Dark flexible cable with connectors → "Power cable" or "USB cable"
✅ Flat metal rectangle with raised edges → "Baking sheet" or "Metal tray"  
✅ Soft fabric with cleaning texture → "Cleaning cloth" or "Kitchen towel"
✅ Hard plastic with buttons/screen → "Electronic device" or "Remote control"
✅ Cylindrical with grip and spout → "Water bottle" or "Spray bottle"

REMEMBER: Identify based on what you SEE, not where you see it. Your response must contain EXACTLY {batch_size} lines in the format "Object N: [name]". Nothing else."""

        return prompt


class IndividualImagePromptTemplates:
    """Prompt templates optimized for individual image analysis"""
    
    @staticmethod
    def build_individual_image_prompt(
        num_objects: int,
        scene_context: Dict[str, Any],
        batch_idx: int = 0
    ) -> str:
        """Build individual image analysis prompt for multi-image processing"""
        
        scene_type = scene_context.get('scene_type', 'indoor space')
        scene_desc = scene_context.get('description', 'General indoor environment')
        activity = scene_context.get('activity', 'various activities')
        num_images = num_objects + 1  # objects + 1 scene context
        
        prompt = f"""INDIVIDUAL IMAGE ANALYSIS - High Accuracy Object Identification (Batch {batch_idx + 1})

SCENE CONTEXT:
- Scene Type: {scene_type}
- Description: {scene_desc}  
- Primary Activity: {activity}

MULTI-IMAGE ANALYSIS APPROACH:
IMAGE 1 (SCENE CONTEXT): Complete scene showing spatial relationships and environment
IMAGES 2-{num_images} (INDIVIDUAL OBJECTS): Each shows one object in high-resolution detail

ANALYSIS METHOD:
For each individual object (Images 2-{num_images}):
1. Use IMAGE 1 (scene) to understand environmental context and spatial relationships
2. Examine the individual object image for detailed characteristics, materials, features
3. Combine scene context with object details for accurate identification
4. Consider typical objects found in this type of environment

RESPONSE FORMAT (MANDATORY - FOLLOW EXACTLY):
Object 1: [concise identification - max 3 words]
Object 2: [concise identification - max 3 words]
Object 3: [concise identification - max 3 words]
{'Object 4: [concise identification - max 3 words]' if num_objects > 3 else ''}
{'Object 5: [concise identification - max 3 words]' if num_objects > 4 else ''}
{'Object 6: [concise identification - max 3 words]' if num_objects > 5 else ''}

CRITICAL REQUIREMENTS:
✅ Use EXACTLY the format "Object N: [identification]"  
✅ Keep identifications under 3 words maximum (e.g. "Air fryer", "Kitchen sink", "Floor mat")
✅ NO additional text, explanations, or formatting beyond the required lines
✅ NO bold (**), italics, brackets, or special characters
✅ NO section headers, context explanations, or additional paragraphs

IDENTIFICATION FOCUS:
{IndividualImagePromptTemplates._get_scene_specific_guidelines(scene_type)}

ADVANTAGES OF INDIVIDUAL IMAGE ANALYSIS:
- Each object gets full attention with high-resolution detail
- No grid confusion or spatial mapping errors
- Direct object-to-identification correlation
- Better material and feature recognition
- Scene context provides environmental clues without interference

Your response must contain EXACTLY {num_objects} lines in the format "Object N: [name]". Nothing else."""
        
        return prompt
    
    @staticmethod
    def _get_scene_specific_guidelines(scene_type: str) -> str:
        """Get scene-specific identification guidelines for individual analysis"""
        
        guidelines = {
            'kitchen': """- Focus on appliance details: air fryers have baskets, coffee makers have glass carafes
- Consider positioning: countertop vs built-in vs floor-level items
- Look for distinguishing features: glass doors, heating elements, handles, spouts
- Material analysis: stainless steel, plastic, ceramic, silicone
- Size context: large appliances vs small tools vs cookware""",
            
            'living_room': """- Distinguish furniture vs electronics vs decor
- Size analysis: large furniture vs small accessories  
- Material focus: fabric, wood, metal, plastic
- Function indicators: screens, buttons, cushions, storage
- Placement context: floor-level vs table-top vs wall-mounted""",
            
            'bedroom': """- Furniture vs personal items vs electronics
- Storage vs seating vs sleeping items
- Material analysis: wood, fabric, metal construction
- Size relationships: large furniture vs small accessories
- Function analysis: storage, comfort, personal use""",
            
            'office': """- Work equipment vs furniture vs storage
- Technology focus: screens, keyboards, cables, devices
- Material analysis: metal, plastic, wood, fabric
- Function indicators: work tools vs storage vs comfort items
- Size context: desktop vs portable vs furniture scale"""
        }
        
        return guidelines.get(scene_type, """- Analyze material composition and surface textures
- Consider size relationships and proportional context  
- Look for functional indicators: buttons, handles, connectors
- Use environmental context to inform likely object types
- Focus on distinctive visual characteristics and features""")
    
    @staticmethod
    def validate_individual_response_format(response: str, expected_objects: int) -> bool:
        """Validate that response follows individual image format requirements"""
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        
        # Check correct number of lines
        if len(lines) != expected_objects:
            logger.warning(f"Response has {len(lines)} lines, expected {expected_objects}")
            return False
        
        # Check format of each line
        import re
        for i, line in enumerate(lines):
            expected_pattern = f"Object {i+1}:"
            if not line.startswith(expected_pattern):
                logger.warning(f"Line {i+1} doesn't match expected format: {line}")
                return False
            
            # Check identification length
            identification = line.split(':', 1)[1].strip() if ':' in line else ""
            if len(identification.split()) > 3:
                logger.warning(f"Identification too long: {identification}")
                return False
        
        return True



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