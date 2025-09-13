"""
Classification Cache Implementation

This module provides an LRU cache for classification results with context awareness,
TTL support, and performance monitoring. It helps reduce LLM API calls by storing
and reusing previous classification results.
"""

import time
import hashlib
import logging
import threading
from typing import Dict, Optional, Any, Tuple, List
from dataclasses import dataclass, asdict
from collections import OrderedDict

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """A single cache entry with metadata."""
    key: str
    value: Dict
    context_hash: Optional[str]
    created_at: float
    last_accessed: float
    access_count: int
    ttl_seconds: Optional[float] = None
    
    def is_expired(self) -> bool:
        """Check if this cache entry has expired."""
        if self.ttl_seconds is None:
            return False
        return time.time() - self.created_at > self.ttl_seconds
    
    def update_access(self):
        """Update access metadata."""
        self.last_accessed = time.time()
        self.access_count += 1


class ClassificationCache:
    """
    LRU cache for classification results with context awareness and TTL support.
    
    Features:
    - LRU eviction policy
    - Time-to-live (TTL) support
    - Context-aware caching
    - Thread-safe operations
    - Performance statistics
    - Memory management
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        ttl_seconds: Optional[float] = 86400,  # 24 hours default
        cleanup_interval: float = 3600  # 1 hour cleanup
    ):
        """
        Initialize the classification cache.
        
        Args:
            max_size: Maximum number of entries to store
            ttl_seconds: Time-to-live for entries in seconds (None for no expiration)
            cleanup_interval: Interval between automatic cleanup runs in seconds
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cleanup_interval = cleanup_interval
        
        # Thread-safe storage
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        
        # Statistics
        self._stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'expirations': 0,
            'total_sets': 0,
            'cleanup_runs': 0
        }
        
        # Last cleanup time
        self._last_cleanup = time.time()
        
        logger.info(f"Initialized ClassificationCache with max_size={max_size}, ttl={ttl_seconds}s")
    
    def _create_cache_key(self, object_name: str, context: Optional[Dict] = None) -> str:
        """
        Create a cache key from object name and context.
        
        Args:
            object_name: Name of the object
            context: Optional context information
            
        Returns:
            Cache key string
        """
        # Normalize object name
        normalized_name = object_name.strip().lower()
        
        # Create context hash if context provided
        context_part = ""
        if context:
            # Sort keys for consistent hashing
            context_str = str(sorted(context.items()))
            context_hash = hashlib.md5(context_str.encode()).hexdigest()[:8]
            context_part = f":{context_hash}"
        
        return f"{normalized_name}{context_part}"
    
    def _create_context_hash(self, context: Optional[Dict] = None) -> Optional[str]:
        """Create a hash of the context for storage."""
        if not context:
            return None
        context_str = str(sorted(context.items()))
        return hashlib.md5(context_str.encode()).hexdigest()
    
    def get(self, object_name: str, context: Optional[Dict] = None) -> Optional[Dict]:
        """
        Get a cached classification result.
        
        Args:
            object_name: Name of the object
            context: Optional context information
            
        Returns:
            Cached result or None if not found/expired
        """
        cache_key = self._create_cache_key(object_name, context)
        
        with self._lock:
            # Check if we need cleanup
            self._maybe_cleanup()
            
            entry = self._cache.get(cache_key)
            if entry is None:
                self._stats['misses'] += 1
                logger.debug(f"Cache miss for key: {cache_key}")
                return None
            
            # Check if expired
            if entry.is_expired():
                del self._cache[cache_key]
                self._stats['expirations'] += 1
                self._stats['misses'] += 1
                logger.debug(f"Cache entry expired for key: {cache_key}")
                return None
            
            # Update access and move to end (most recently used)
            entry.update_access()
            self._cache.move_to_end(cache_key)
            self._stats['hits'] += 1
            
            logger.debug(f"Cache hit for key: {cache_key}")
            return entry.value.copy()  # Return a copy to prevent mutation
    
    def set(
        self, 
        object_name: str, 
        classification_result: Dict, 
        context: Optional[Dict] = None,
        ttl_override: Optional[float] = None
    ):
        """
        Store a classification result in the cache.
        
        Args:
            object_name: Name of the object
            classification_result: Classification result to cache
            context: Optional context information
            ttl_override: Override the default TTL for this entry
        """
        cache_key = self._create_cache_key(object_name, context)
        context_hash = self._create_context_hash(context)
        
        with self._lock:
            current_time = time.time()
            ttl = ttl_override if ttl_override is not None else self.ttl_seconds
            
            # Create new cache entry
            entry = CacheEntry(
                key=cache_key,
                value=classification_result.copy(),  # Store a copy
                context_hash=context_hash,
                created_at=current_time,
                last_accessed=current_time,
                access_count=1,
                ttl_seconds=ttl
            )
            
            # Add to cache
            self._cache[cache_key] = entry
            self._cache.move_to_end(cache_key)  # Mark as most recently used
            self._stats['total_sets'] += 1
            
            # Evict if over capacity
            if len(self._cache) > self.max_size:
                self._evict_lru()
            
            logger.debug(f"Cached result for key: {cache_key}")
    
    def _evict_lru(self):
        """Evict the least recently used entry."""
        if self._cache:
            evicted_key, _ = self._cache.popitem(last=False)  # Remove first (LRU)
            self._stats['evictions'] += 1
            logger.debug(f"Evicted LRU entry: {evicted_key}")
    
    def _maybe_cleanup(self):
        """Run cleanup if enough time has passed."""
        current_time = time.time()
        if current_time - self._last_cleanup > self.cleanup_interval:
            self._cleanup_expired()
            self._last_cleanup = current_time
    
    def _cleanup_expired(self):
        """Remove all expired entries."""
        if self.ttl_seconds is None:
            return
        
        current_time = time.time()
        expired_keys = []
        
        for key, entry in self._cache.items():
            if entry.is_expired():
                expired_keys.append(key)
        
        for key in expired_keys:
            del self._cache[key]
            self._stats['expirations'] += 1
        
        if expired_keys:
            self._stats['cleanup_runs'] += 1
            logger.debug(f"Cleanup removed {len(expired_keys)} expired entries")
    
    def clear(self):
        """Clear all cached entries."""
        with self._lock:
            self._cache.clear()
            logger.info("Cache cleared")
    
    def remove(self, object_name: str, context: Optional[Dict] = None) -> bool:
        """
        Remove a specific entry from the cache.
        
        Args:
            object_name: Name of the object
            context: Optional context information
            
        Returns:
            True if entry was removed, False if not found
        """
        cache_key = self._create_cache_key(object_name, context)
        
        with self._lock:
            if cache_key in self._cache:
                del self._cache[cache_key]
                logger.debug(f"Removed cache entry: {cache_key}")
                return True
            return False
    
    def get_size(self) -> int:
        """Get current number of cached entries."""
        with self._lock:
            return len(self._cache)
    
    def get_hit_rate(self) -> float:
        """Get cache hit rate as a percentage."""
        total_requests = self._stats['hits'] + self._stats['misses']
        if total_requests == 0:
            return 0.0
        return (self._stats['hits'] / total_requests) * 100
    
    def get_statistics(self) -> Dict:
        """Get comprehensive cache statistics."""
        with self._lock:
            total_requests = self._stats['hits'] + self._stats['misses']
            
            stats = {
                'cache_size': len(self._cache),
                'max_size': self.max_size,
                'hit_rate_percent': self.get_hit_rate(),
                'total_requests': total_requests,
                **self._stats.copy()
            }
            
            # Memory usage estimation (rough)
            if self._cache:
                # Estimate memory per entry
                sample_entry = next(iter(self._cache.values()))
                estimated_entry_size = len(str(asdict(sample_entry)))
                stats['estimated_memory_bytes'] = estimated_entry_size * len(self._cache)
            else:
                stats['estimated_memory_bytes'] = 0
            
            return stats
    
    def get_entries_by_access_time(self, limit: int = 10) -> List[Dict]:
        """
        Get most recently accessed entries.
        
        Args:
            limit: Maximum number of entries to return
            
        Returns:
            List of entry information dictionaries
        """
        with self._lock:
            entries = []
            for entry in list(self._cache.values())[-limit:]:
                entries.append({
                    'key': entry.key,
                    'last_accessed': entry.last_accessed,
                    'access_count': entry.access_count,
                    'age_seconds': time.time() - entry.created_at,
                    'has_context': entry.context_hash is not None
                })
            return entries
    
    def get_memory_info(self) -> Dict:
        """Get detailed memory usage information."""
        with self._lock:
            if not self._cache:
                return {
                    'total_entries': 0,
                    'estimated_total_bytes': 0,
                    'average_entry_size': 0
                }
            
            # Sample a few entries to estimate size
            sample_size = min(10, len(self._cache))
            sample_entries = list(self._cache.values())[:sample_size]
            total_sample_size = sum(len(str(asdict(entry))) for entry in sample_entries)
            avg_entry_size = total_sample_size / sample_size
            
            return {
                'total_entries': len(self._cache),
                'estimated_total_bytes': int(avg_entry_size * len(self._cache)),
                'average_entry_size': int(avg_entry_size),
                'sample_size': sample_size
            }
    
    def optimize(self):
        """Run optimization tasks - cleanup expired entries and defragment."""
        with self._lock:
            # Force cleanup
            self._cleanup_expired()
            
            # Rebuild OrderedDict to defragment memory
            if self._cache:
                old_cache = self._cache
                self._cache = OrderedDict()
                
                # Re-add entries in LRU order (oldest first)
                sorted_entries = sorted(
                    old_cache.values(), 
                    key=lambda e: e.last_accessed
                )
                
                for entry in sorted_entries:
                    self._cache[entry.key] = entry
                
                logger.info("Cache optimized and defragmented")


class CacheMetrics:
    """Metrics collector for cache performance analysis."""
    
    def __init__(self, cache: ClassificationCache):
        self.cache = cache
        self._start_time = time.time()
    
    def get_performance_report(self) -> Dict:
        """Generate a comprehensive performance report."""
        stats = self.cache.get_statistics()
        memory_info = self.cache.get_memory_info()
        recent_entries = self.cache.get_entries_by_access_time(5)
        
        runtime_hours = (time.time() - self._start_time) / 3600
        
        return {
            'runtime_hours': round(runtime_hours, 2),
            'cache_efficiency': {
                'hit_rate_percent': stats['hit_rate_percent'],
                'total_requests': stats['total_requests'],
                'hits': stats['hits'],
                'misses': stats['misses']
            },
            'cache_health': {
                'size_utilization_percent': (stats['cache_size'] / stats['max_size']) * 100,
                'evictions': stats['evictions'],
                'expirations': stats['expirations'],
                'cleanup_runs': stats['cleanup_runs']
            },
            'memory_usage': memory_info,
            'recent_activity': recent_entries
        }