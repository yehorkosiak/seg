"""
Configuration Manager for Category Classification System

This module handles loading, validation, and management of category classification
configurations including patterns, rules, and LLM settings.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import jsonschema

logger = logging.getLogger(__name__)


@dataclass
class CategoryConfig:
    """Configuration for a single category."""
    patterns: List[str]
    default_classification: str
    context_rules: Optional[Dict] = None
    description: Optional[str] = None
    examples: Optional[List[str]] = None


@dataclass
class LLMConfig:
    """Configuration for LLM integration."""
    model: str = "gpt-3.5-turbo"
    max_tokens: int = 500
    temperature: float = 0.1
    batch_size: int = 10
    confidence_threshold: float = 0.7
    timeout_seconds: int = 30
    max_retries: int = 3


@dataclass
class ClassificationConfig:
    """Main configuration class for the classification system."""
    version: str
    categories: Dict[str, CategoryConfig]
    llm_config: LLMConfig
    cache_config: Optional[Dict] = None
    performance_config: Optional[Dict] = None


class ConfigManager:
    """
    Manages configuration loading, validation, and access for the classification system.
    
    Features:
    - JSON schema validation
    - Configuration versioning
    - Hot reloading support
    - Default configuration generation
    - Environment-specific overrides
    """
    
    # JSON Schema for configuration validation
    CONFIG_SCHEMA = {
        "type": "object",
        "properties": {
            "version": {"type": "string"},
            "categories": {
                "type": "object",
                "patternProperties": {
                    "^[A-Za-z_][A-Za-z0-9_]*$": {
                        "type": "object",
                        "properties": {
                            "patterns": {
                                "type": "array",
                                "items": {"type": "string"},
                                "minItems": 1
                            },
                            "default_classification": {
                                "type": "string",
                                "enum": ["Personal", "Structural"]
                            },
                            "context_rules": {"type": "object"},
                            "description": {"type": "string"},
                            "examples": {
                                "type": "array",
                                "items": {"type": "string"}
                            }
                        },
                        "required": ["patterns", "default_classification"]
                    }
                }
            },
            "llm_config": {
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "max_tokens": {"type": "integer", "minimum": 100},
                    "temperature": {"type": "number", "minimum": 0, "maximum": 2},
                    "batch_size": {"type": "integer", "minimum": 1, "maximum": 50},
                    "confidence_threshold": {"type": "number", "minimum": 0, "maximum": 1},
                    "timeout_seconds": {"type": "integer", "minimum": 5},
                    "max_retries": {"type": "integer", "minimum": 0}
                }
            },
            "cache_config": {"type": "object"},
            "performance_config": {"type": "object"}
        },
        "required": ["version", "categories", "llm_config"]
    }
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file. If None, uses default location.
        """
        self.config_path = Path(config_path) if config_path else self._get_default_config_path()
        self.config: Optional[ClassificationConfig] = None
        self._load_config()
    
    def _get_default_config_path(self) -> Path:
        """Get default configuration file path."""
        # Look for config in project root/config directory
        current_dir = Path(__file__).parent.parent.parent  # Go up to project root
        config_dir = current_dir / "config"
        config_dir.mkdir(exist_ok=True)
        return config_dir / "categories.json"
    
    def _load_config(self):
        """Load configuration from file with validation."""
        try:
            if not self.config_path.exists():
                logger.info(f"Config file not found at {self.config_path}, creating default config")
                self._create_default_config()
            
            with open(self.config_path, 'r') as f:
                config_data = json.load(f)
            
            # Validate against schema
            jsonschema.validate(config_data, self.CONFIG_SCHEMA)
            
            # Convert to typed configuration
            self.config = self._parse_config(config_data)
            
            logger.info(f"Successfully loaded configuration from {self.config_path}")
            logger.info(f"Loaded {len(self.config.categories)} categories: {list(self.config.categories.keys())}")
            
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in config file {self.config_path}: {e}")
            raise
        except jsonschema.ValidationError as e:
            logger.error(f"Configuration validation failed: {e.message}")
            raise
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise
    
    def _parse_config(self, config_data: Dict) -> ClassificationConfig:
        """Parse raw configuration data into typed objects."""
        # Parse categories
        categories = {}
        for name, cat_data in config_data['categories'].items():
            categories[name] = CategoryConfig(
                patterns=cat_data['patterns'],
                default_classification=cat_data['default_classification'],
                context_rules=cat_data.get('context_rules'),
                description=cat_data.get('description'),
                examples=cat_data.get('examples')
            )
        
        # Parse LLM config
        llm_data = config_data.get('llm_config', {})
        llm_config = LLMConfig(
            model=llm_data.get('model', 'gpt-3.5-turbo'),
            max_tokens=llm_data.get('max_tokens', 500),
            temperature=llm_data.get('temperature', 0.1),
            batch_size=llm_data.get('batch_size', 10),
            confidence_threshold=llm_data.get('confidence_threshold', 0.7),
            timeout_seconds=llm_data.get('timeout_seconds', 30),
            max_retries=llm_data.get('max_retries', 3)
        )
        
        return ClassificationConfig(
            version=config_data['version'],
            categories=categories,
            llm_config=llm_config,
            cache_config=config_data.get('cache_config'),
            performance_config=config_data.get('performance_config')
        )
    
    def _create_default_config(self):
        """Create a default configuration file."""
        default_config = {
            "version": "1.0",
            "categories": {
                "Electronics": {
                    "patterns": [
                        r"\b(tv|television|display|monitor|screen)\b",
                        r"\b(computer|laptop|tablet|pc|desktop)\b",
                        r"\b(phone|smartphone|mobile|cellphone)\b",
                        r"\b(speaker|stereo|audio|sound|music)\b",
                        r"\b(camera|video|recording|webcam)\b",
                        r"\b(router|modem|wifi|network)\b",
                        r"\b(gaming|console|playstation|xbox|nintendo)\b"
                    ],
                    "default_classification": "Personal",
                    "description": "Electronic devices and gadgets",
                    "examples": ["TV", "laptop", "smartphone", "gaming console"]
                },
                "Appliances": {
                    "patterns": [
                        r"\b(refrigerator|fridge|freezer|icebox)\b",
                        r"\b(dishwasher|dish\s*washer)\b",
                        r"\b(oven|stove|range|cooktop|burner)\b",
                        r"\b(microwave|micro\s*wave)\b",
                        r"\b(washer|dryer|laundry)\b",
                        r"\b(water\s*heater|furnace|hvac|ac|air\s*conditioning)\b",
                        r"\b(garbage\s*disposal|trash\s*compactor)\b"
                    ],
                    "default_classification": "Structural",
                    "description": "Large household appliances",
                    "examples": ["refrigerator", "dishwasher", "oven", "washing machine"]
                },
                "Furniture": {
                    "patterns": [
                        r"\b(sofa|couch|loveseat|sectional|settee)\b",
                        r"\b(chair|armchair|recliner|stool|bench)\b",
                        r"\b(table|desk|nightstand|end\s*table|coffee\s*table)\b",
                        r"\b(bed|mattress|headboard|footboard|bedframe)\b",
                        r"\b(dresser|wardrobe|closet|armoire|chest)\b",
                        r"\b(bookshelf|shelf|shelving|cabinet|cupboard)\b",
                        r"\b(ottoman|footrest|bean\s*bag)\b"
                    ],
                    "default_classification": "Structural",
                    "description": "Furniture and seating",
                    "examples": ["sofa", "dining table", "office chair", "bookshelf"]
                },
                "Fixtures": {
                    "patterns": [
                        r"\b(toilet|sink|faucet|tap)\b",
                        r"\b(bathtub|shower|tub|bath)\b",
                        r"\b(light|lighting|lamp|fixture|chandelier)\b",
                        r"\b(ceiling\s*fan|ventilation|vent)\b",
                        r"\b(mirror|vanity)\b",
                        r"\b(door|window|blinds|curtains|drapes)\b"
                    ],
                    "default_classification": "Structural",
                    "description": "Built-in fixtures and fittings",
                    "examples": ["bathroom sink", "ceiling light", "shower", "window"]
                },
                "Decor": {
                    "patterns": [
                        r"\b(artwork|painting|picture|photo|frame)\b",
                        r"\b(plant|flower|vase|pot|planter)\b",
                        r"\b(sculpture|statue|figurine|ornament)\b",
                        r"\b(candle|candlestick|holder)\b",
                        r"\b(rug|carpet|mat|runner)\b",
                        r"\b(pillow|cushion|throw|blanket)\b",
                        r"\b(clock|wall\s*clock|timepiece)\b"
                    ],
                    "default_classification": "Personal",
                    "description": "Decorative items and accessories",
                    "examples": ["artwork", "houseplant", "decorative vase", "throw pillow"]
                },
                "Tools": {
                    "patterns": [
                        r"\b(tool|hammer|screwdriver|wrench|pliers)\b",
                        r"\b(drill|saw|sanders?|grinder)\b",
                        r"\b(ladder|step\s*ladder|extension\s*ladder)\b",
                        r"\b(vacuum|cleaner|mop|broom|brush)\b",
                        r"\b(garden|lawn|mower|trimmer|hose)\b"
                    ],
                    "default_classification": "Personal",
                    "description": "Tools and equipment",
                    "examples": ["power drill", "vacuum cleaner", "garden hose", "step ladder"]
                }
            },
            "llm_config": {
                "model": "gpt-3.5-turbo",
                "max_tokens": 500,
                "temperature": 0.1,
                "batch_size": 10,
                "confidence_threshold": 0.7,
                "timeout_seconds": 30,
                "max_retries": 3
            },
            "cache_config": {
                "max_size": 1000,
                "ttl_hours": 24,
                "enabled": True
            },
            "performance_config": {
                "pattern_match_timeout_ms": 100,
                "llm_fallback_enabled": True,
                "batch_processing_enabled": True
            }
        }
        
        # Create config directory if it doesn't exist
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Write default config
        with open(self.config_path, 'w') as f:
            json.dump(default_config, f, indent=2)
        
        logger.info(f"Created default configuration at {self.config_path}")
    
    def get_config(self) -> ClassificationConfig:
        """Get the current configuration."""
        if self.config is None:
            raise RuntimeError("Configuration not loaded")
        return self.config
    
    def get_category_patterns(self) -> Dict:
        """Get category patterns in the format expected by PatternMatcher."""
        config = self.get_config()
        patterns = {}
        
        for name, category in config.categories.items():
            patterns[name] = {
                'patterns': category.patterns,
                'default_classification': category.default_classification,
                'context_rules': category.context_rules or {}
            }
        
        return patterns
    
    def get_llm_config(self) -> LLMConfig:
        """Get LLM configuration."""
        return self.get_config().llm_config
    
    def get_categories(self) -> List[str]:
        """Get list of all configured categories."""
        return list(self.get_config().categories.keys())
    
    def get_category_info(self, category: str) -> Optional[CategoryConfig]:
        """Get detailed information for a specific category."""
        config = self.get_config()
        return config.categories.get(category)
    
    def reload_config(self):
        """Reload configuration from file."""
        logger.info("Reloading configuration...")
        self._load_config()
    
    def validate_config_file(self, config_path: str) -> bool:
        """
        Validate a configuration file without loading it.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            True if valid, False otherwise
        """
        try:
            with open(config_path, 'r') as f:
                config_data = json.load(f)
            
            jsonschema.validate(config_data, self.CONFIG_SCHEMA)
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed for {config_path}: {e}")
            return False
    
    def export_config(self, output_path: str):
        """Export current configuration to a file."""
        config = self.get_config()
        
        # Convert to dictionary format
        config_dict = {
            'version': config.version,
            'categories': {
                name: asdict(category) for name, category in config.categories.items()
            },
            'llm_config': asdict(config.llm_config),
            'cache_config': config.cache_config,
            'performance_config': config.performance_config
        }
        
        with open(output_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"Configuration exported to {output_path}")
    
    def get_config_summary(self) -> Dict:
        """Get a summary of the current configuration."""
        config = self.get_config()
        
        pattern_counts = {}
        for name, category in config.categories.items():
            pattern_counts[name] = len(category.patterns)
        
        return {
            'version': config.version,
            'config_path': str(self.config_path),
            'categories': list(config.categories.keys()),
            'pattern_counts': pattern_counts,
            'total_patterns': sum(pattern_counts.values()),
            'llm_model': config.llm_config.model,
            'cache_enabled': config.cache_config.get('enabled', False) if config.cache_config else False
        }