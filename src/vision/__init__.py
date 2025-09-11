"""
Vision Pipeline Module - Hybrid YOLOE + GPT Vision Integration

This module provides intelligent object recognition by combining:
- Local YOLOE detection for fast, cost-effective initial detection
- GPT Vision API for context-aware deep analysis
- Smart batching and optimization to minimize API costs
"""

from .pipeline import VisionPipeline
from .context_analyzer import ContextAnalyzer
from .object_batcher import ObjectBatcher
from .knowledge_synthesizer import KnowledgeSynthesizer

__all__ = [
    'VisionPipeline',
    'ContextAnalyzer', 
    'ObjectBatcher',
    'KnowledgeSynthesizer'
]