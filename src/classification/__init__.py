"""
Category Classification System for SegmentationPH

This module provides intelligent category and classification functionality for detected objects.
It uses a hybrid approach combining pattern matching with LLM fallback for optimal cost and accuracy.

Main components:
- CategoryClassifier: Main orchestrator for classification
- PatternMatcher: Fast regex-based category detection  
- LLMClient: OpenAI API integration with batching
- ClassificationCache: LRU cache for classification results
- ConfigManager: Configuration and pattern management
"""

from .category_classifier import CategoryClassifier
from .pattern_matcher import PatternMatcher
from .llm_client import LLMClient
from .cache import ClassificationCache
from .config_manager import ConfigManager

__version__ = "1.0.0"
__all__ = [
    "CategoryClassifier",
    "PatternMatcher", 
    "LLMClient",
    "ClassificationCache",
    "ConfigManager"
]