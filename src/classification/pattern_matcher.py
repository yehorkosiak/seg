"""
Pattern Matcher for Category Classification

This module provides fast, regex-based pattern matching for object categorization.
It uses compiled regular expressions to efficiently match object names against
predefined category patterns with confidence scoring.
"""

import re
import logging
from typing import Dict, List, Tuple, Optional, Pattern
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CategoryMatch:
    """Represents a category match with metadata."""
    category: str
    classification: str
    confidence: float
    matched_pattern: str
    pattern_name: str


class PatternMatcher:
    """
    Fast regex-based pattern matching for object categorization.
    
    Features:
    - Compiled regex patterns for optimal performance
    - Confidence scoring based on match quality
    - Support for synonym patterns and variations
    - Case-insensitive matching with word boundary detection
    """
    
    def __init__(self, category_patterns: Dict):
        """
        Initialize pattern matcher with category configuration.
        
        Args:
            category_patterns: Dictionary mapping categories to pattern definitions
        """
        self.category_patterns = category_patterns
        self.compiled_patterns = self._compile_patterns()
        logger.info(f"Initialized PatternMatcher with {len(self.compiled_patterns)} patterns")
    
    def _compile_patterns(self) -> Dict[str, List[Tuple[Pattern, str, str, str]]]:
        """
        Compile regex patterns for efficient matching.
        
        Returns:
            Dictionary mapping category to list of (pattern, classification, pattern_name, raw_pattern) tuples
        """
        compiled = {}
        
        for category, config in self.category_patterns.items():
            patterns = []
            classification = config.get('default_classification', 'Unknown')
            
            for i, pattern_str in enumerate(config.get('patterns', [])):
                try:
                    # Ensure patterns match whole words with word boundaries
                    if not pattern_str.startswith(r'\b'):
                        pattern_str = r'\b' + pattern_str
                    if not pattern_str.endswith(r'\b'):
                        pattern_str = pattern_str + r'\b'
                    
                    compiled_pattern = re.compile(pattern_str, re.IGNORECASE)
                    pattern_name = f"{category}_pattern_{i+1}"
                    
                    patterns.append((compiled_pattern, classification, pattern_name, pattern_str))
                    
                except re.error as e:
                    logger.warning(f"Invalid regex pattern for {category}: {pattern_str} - {e}")
                    continue
            
            if patterns:
                compiled[category] = patterns
                logger.debug(f"Compiled {len(patterns)} patterns for category: {category}")
        
        return compiled
    
    def find_category_matches(self, object_name: str) -> List[CategoryMatch]:
        """
        Find all category matches for an object name.
        
        Args:
            object_name: Name of the object to classify
            
        Returns:
            List of CategoryMatch objects sorted by confidence (descending)
        """
        if not object_name or not object_name.strip():
            return []
        
        matches = []
        object_name_clean = object_name.strip().lower()
        
        for category, patterns in self.compiled_patterns.items():
            for pattern, classification, pattern_name, raw_pattern in patterns:
                match = pattern.search(object_name_clean)
                if match:
                    confidence = self._calculate_confidence(object_name_clean, match, raw_pattern)
                    
                    category_match = CategoryMatch(
                        category=category,
                        classification=classification,
                        confidence=confidence,
                        matched_pattern=raw_pattern,
                        pattern_name=pattern_name
                    )
                    matches.append(category_match)
        
        # Sort by confidence descending, then by category name for consistency
        matches.sort(key=lambda m: (-m.confidence, m.category))
        
        logger.debug(f"Found {len(matches)} matches for '{object_name}': {[m.category for m in matches[:3]]}")
        return matches
    
    def get_best_match(self, object_name: str) -> Optional[CategoryMatch]:
        """
        Get the highest confidence category match.
        
        Args:
            object_name: Name of the object to classify
            
        Returns:
            Best CategoryMatch or None if no matches found
        """
        matches = self.find_category_matches(object_name)
        return matches[0] if matches else None
    
    def _calculate_confidence(self, object_name: str, match: re.Match, pattern: str) -> float:
        """
        Calculate confidence score for a pattern match.
        
        Args:
            object_name: Original object name
            match: Regex match object
            pattern: Raw regex pattern string
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        base_confidence = 0.8  # Base confidence for any match
        
        # Boost for exact matches
        matched_text = match.group(0)
        if matched_text == object_name:
            base_confidence = 0.95
        
        # Boost for longer matches (more specific)
        match_length_ratio = len(matched_text) / len(object_name)
        length_boost = min(0.1, match_length_ratio * 0.1)
        
        # Boost for matches at word start
        start_boost = 0.05 if match.start() == 0 else 0.0
        
        # Penalty for very short matches in long names
        if len(matched_text) < 3 and len(object_name) > 10:
            base_confidence -= 0.1
        
        confidence = min(0.99, base_confidence + length_boost + start_boost)
        return max(0.1, confidence)  # Minimum confidence of 0.1
    
    def has_category_patterns(self, category: str) -> bool:
        """Check if patterns exist for a given category."""
        return category in self.compiled_patterns
    
    def get_pattern_count(self) -> int:
        """Get total number of compiled patterns."""
        return sum(len(patterns) for patterns in self.compiled_patterns.values())
    
    def get_categories(self) -> List[str]:
        """Get list of all categories with patterns."""
        return list(self.compiled_patterns.keys())
    
    def get_pattern_info(self) -> Dict[str, int]:
        """Get pattern count per category for debugging."""
        return {category: len(patterns) for category, patterns in self.compiled_patterns.items()}


class PatternMatcherStats:
    """Statistics tracker for pattern matching performance."""
    
    def __init__(self):
        self.total_matches = 0
        self.successful_matches = 0
        self.category_match_counts = {}
        self.confidence_distribution = []
    
    def record_match(self, object_name: str, matches: List[CategoryMatch]):
        """Record pattern matching results for statistics."""
        self.total_matches += 1
        
        if matches:
            self.successful_matches += 1
            best_match = matches[0]
            
            # Track category usage
            if best_match.category not in self.category_match_counts:
                self.category_match_counts[best_match.category] = 0
            self.category_match_counts[best_match.category] += 1
            
            # Track confidence distribution
            self.confidence_distribution.append(best_match.confidence)
    
    def get_statistics(self) -> Dict:
        """Get comprehensive matching statistics."""
        success_rate = (self.successful_matches / self.total_matches) if self.total_matches > 0 else 0
        avg_confidence = sum(self.confidence_distribution) / len(self.confidence_distribution) if self.confidence_distribution else 0
        
        return {
            'total_matches_attempted': self.total_matches,
            'successful_matches': self.successful_matches,
            'success_rate': success_rate,
            'average_confidence': avg_confidence,
            'category_usage': self.category_match_counts,
            'confidence_range': {
                'min': min(self.confidence_distribution) if self.confidence_distribution else 0,
                'max': max(self.confidence_distribution) if self.confidence_distribution else 0
            }
        }