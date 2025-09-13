"""
LLM Client for Category Classification

This module provides OpenAI API integration with intelligent batching, 
cost optimization, and error handling for object classification tasks.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import asyncio

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class ClassificationRequest:
    """Individual classification request."""
    object_name: str
    context: Optional[Dict] = None
    categories: Optional[List[str]] = None
    request_id: Optional[str] = None


@dataclass
class ClassificationResult:
    """Classification result with metadata."""
    object_name: str
    category: str
    classification: str  # Personal or Structural
    confidence: float
    reasoning: Optional[str] = None
    request_id: Optional[str] = None
    processing_time_ms: Optional[float] = None


@dataclass
class BatchResult:
    """Result of a batch classification operation."""
    results: List[ClassificationResult]
    total_tokens: int
    cost_estimate: float
    processing_time_ms: float
    success_count: int
    error_count: int
    errors: List[str]


class LLMClient:
    """
    OpenAI API client for object classification with batching and cost optimization.
    
    Features:
    - Intelligent batching to reduce API costs
    - Retry logic with exponential backoff
    - Token usage tracking and cost estimation
    - Structured output parsing
    - Error handling and fallback strategies
    """
    
    # Cost per token for different models (approximate)
    TOKEN_COSTS = {
        "gpt-3.5-turbo": {"input": 0.0010, "output": 0.0020},  # per 1K tokens
        "gpt-4o": {"input": 0.0025, "output": 0.0100},
        "gpt-4o-mini": {"input": 0.000150, "output": 0.000600}
    }
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-3.5-turbo", 
        max_tokens: int = 500,
        temperature: float = 0.1,
        timeout_seconds: int = 30,
        max_retries: int = 3,
        batch_size: int = 10
    ):
        """
        Initialize LLM client.
        
        Args:
            api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided)
            model: Model to use for classification
            max_tokens: Maximum tokens per response
            temperature: Sampling temperature
            timeout_seconds: Request timeout
            max_retries: Maximum retry attempts
            batch_size: Maximum objects per batch request
        """
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI library not installed. Install with: pip install openai")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable or provide api_key parameter.")
        
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.batch_size = batch_size
        
        # Initialize OpenAI client
        self.client = OpenAI(
            api_key=self.api_key,
            timeout=timeout_seconds,
            max_retries=max_retries
        )
        
        # Statistics tracking
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'total_tokens': 0,
            'total_cost': 0.0,
            'average_response_time': 0.0,
            'batch_requests': 0,
            'objects_classified': 0
        }
        
        logger.info(f"Initialized LLMClient with model={model}, batch_size={batch_size}")
    
    def classify_single(
        self, 
        object_name: str, 
        categories: List[str],
        context: Optional[Dict] = None
    ) -> ClassificationResult:
        """
        Classify a single object.
        
        Args:
            object_name: Name of object to classify
            categories: Available categories
            context: Optional context information
            
        Returns:
            Classification result
        """
        request = ClassificationRequest(
            object_name=object_name,
            context=context,
            categories=categories,
            request_id=f"single_{int(time.time())}"
        )
        
        batch_result = self.classify_batch([request])
        
        if batch_result.results:
            return batch_result.results[0]
        else:
            # Return error result
            return ClassificationResult(
                object_name=object_name,
                category="Unknown",
                classification="Unknown",
                confidence=0.0,
                reasoning="Classification failed"
            )
    
    def classify_batch(self, requests: List[ClassificationRequest]) -> BatchResult:
        """
        Classify multiple objects in a single API call.
        
        Args:
            requests: List of classification requests
            
        Returns:
            Batch classification results
        """
        if not requests:
            return BatchResult(
                results=[], total_tokens=0, cost_estimate=0.0,
                processing_time_ms=0.0, success_count=0, error_count=0, errors=[]
            )
        
        start_time = time.time()
        
        try:
            # Build prompt
            prompt = self._build_batch_prompt(requests)
            
            # Make API call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a professional home inventory specialist. Classify household objects into categories and determine if they are typically Personal items (owned by individuals) or Structural items (part of the house/building)."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                response_format={"type": "json_object"}
            )
            
            # Parse response
            results = self._parse_batch_response(response, requests)
            
            # Calculate metrics
            processing_time = (time.time() - start_time) * 1000  # ms
            total_tokens = response.usage.total_tokens
            cost_estimate = self._calculate_cost(total_tokens)
            
            # Update statistics
            self._update_stats(requests, results, total_tokens, cost_estimate, processing_time)
            
            return BatchResult(
                results=results,
                total_tokens=total_tokens,
                cost_estimate=cost_estimate,
                processing_time_ms=processing_time,
                success_count=len([r for r in results if r.confidence > 0]),
                error_count=len([r for r in results if r.confidence == 0]),
                errors=[]
            )
            
        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            error_msg = f"Batch classification failed: {str(e)}"
            logger.error(error_msg)
            
            # Return error results for all requests
            error_results = [
                ClassificationResult(
                    object_name=req.object_name,
                    category="Unknown",
                    classification="Unknown", 
                    confidence=0.0,
                    reasoning=error_msg,
                    request_id=req.request_id
                )
                for req in requests
            ]
            
            self.stats['failed_requests'] += 1
            
            return BatchResult(
                results=error_results,
                total_tokens=0,
                cost_estimate=0.0,
                processing_time_ms=processing_time,
                success_count=0,
                error_count=len(requests),
                errors=[error_msg]
            )
    
    def _build_batch_prompt(self, requests: List[ClassificationRequest]) -> str:
        """Build optimized prompt for batch classification."""
        # Get all unique categories from requests
        all_categories = set()
        for req in requests:
            if req.categories:
                all_categories.update(req.categories)
        
        categories_str = ", ".join(sorted(all_categories)) if all_categories else "Electronics, Appliances, Furniture, Fixtures, Decor, Tools, Other"
        
        # Build objects list with context
        objects_info = []
        for i, req in enumerate(requests):
            obj_info = f'{i+1}. "{req.object_name}"'
            if req.context:
                context_parts = []
                if 'room' in req.context:
                    context_parts.append(f"room: {req.context['room']}")
                if 'location' in req.context:
                    context_parts.append(f"location: {req.context['location']}")
                if 'size' in req.context:
                    context_parts.append(f"size: {req.context['size']}")
                
                if context_parts:
                    obj_info += f" ({', '.join(context_parts)})"
            
            objects_info.append(obj_info)
        
        objects_list = '\n'.join(objects_info)
        
        prompt = f"""Classify these household objects into categories and determine their classification:

Objects to classify:
{objects_list}

Categories: {categories_str}

Classification Rules:
- Personal: Items typically owned by individuals (clothes, phones, laptops, personal decor, small appliances they own)
- Structural: Items that are part of the house/building (built-in appliances, fixtures, large furniture, HVAC systems)

Return a JSON object with an "objects" array. Each object should have:
- "index": the number from the list
- "name": the object name
- "category": chosen category
- "classification": "Personal" or "Structural"  
- "confidence": 0.0-1.0 confidence score
- "reasoning": brief explanation (optional)

Example format:
{{
  "objects": [
    {{"index": 1, "name": "smart TV", "category": "Electronics", "classification": "Personal", "confidence": 0.9, "reasoning": "Usually owned by residents"}},
    {{"index": 2, "name": "kitchen sink", "category": "Fixtures", "classification": "Structural", "confidence": 0.95, "reasoning": "Built into house"}}
  ]
}}"""
        
        return prompt
    
    def _parse_batch_response(
        self, 
        response: Any, 
        requests: List[ClassificationRequest]
    ) -> List[ClassificationResult]:
        """Parse OpenAI response into ClassificationResult objects."""
        results = []
        
        try:
            # Parse JSON response
            content = response.choices[0].message.content
            parsed = json.loads(content)
            
            # Create lookup for requests by index
            request_lookup = {i+1: req for i, req in enumerate(requests)}
            
            # Process each object in response
            for obj in parsed.get('objects', []):
                index = obj.get('index', 0)
                request = request_lookup.get(index)
                
                if request:
                    result = ClassificationResult(
                        object_name=obj.get('name', request.object_name),
                        category=obj.get('category', 'Unknown'),
                        classification=obj.get('classification', 'Unknown'),
                        confidence=float(obj.get('confidence', 0.0)),
                        reasoning=obj.get('reasoning'),
                        request_id=request.request_id,
                        processing_time_ms=None  # Set by caller
                    )
                    results.append(result)
            
            # Fill in any missing results
            for i, req in enumerate(requests):
                if not any(r.request_id == req.request_id for r in results):
                    # Create fallback result
                    fallback = ClassificationResult(
                        object_name=req.object_name,
                        category='Other',
                        classification='Unknown',
                        confidence=0.1,
                        reasoning='No classification returned from API',
                        request_id=req.request_id
                    )
                    results.append(fallback)
            
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            # Return fallback results
            results = [
                ClassificationResult(
                    object_name=req.object_name,
                    category='Other',
                    classification='Unknown',
                    confidence=0.1,
                    reasoning='JSON parsing failed',
                    request_id=req.request_id
                )
                for req in requests
            ]
        
        except Exception as e:
            logger.error(f"Error parsing response: {e}")
            results = [
                ClassificationResult(
                    object_name=req.object_name,
                    category='Unknown',
                    classification='Unknown',
                    confidence=0.0,
                    reasoning=f'Parsing error: {str(e)}',
                    request_id=req.request_id
                )
                for req in requests
            ]
        
        return results
    
    def _calculate_cost(self, total_tokens: int) -> float:
        """Calculate estimated cost for token usage."""
        if self.model not in self.TOKEN_COSTS:
            # Use GPT-3.5-turbo as fallback
            cost_info = self.TOKEN_COSTS["gpt-3.5-turbo"]
        else:
            cost_info = self.TOKEN_COSTS[self.model]
        
        # Assume roughly 70% input tokens, 30% output tokens
        input_tokens = int(total_tokens * 0.7)
        output_tokens = int(total_tokens * 0.3)
        
        input_cost = (input_tokens / 1000) * cost_info["input"]
        output_cost = (output_tokens / 1000) * cost_info["output"]
        
        return input_cost + output_cost
    
    def _update_stats(
        self, 
        requests: List[ClassificationRequest],
        results: List[ClassificationResult],
        tokens: int,
        cost: float,
        processing_time: float
    ):
        """Update internal statistics."""
        self.stats['total_requests'] += 1
        self.stats['batch_requests'] += 1
        self.stats['objects_classified'] += len(requests)
        self.stats['total_tokens'] += tokens
        self.stats['total_cost'] += cost
        
        # Update average response time
        prev_avg = self.stats['average_response_time']
        total_reqs = self.stats['total_requests']
        self.stats['average_response_time'] = (prev_avg * (total_reqs - 1) + processing_time) / total_reqs
        
        # Count successful results
        successful = len([r for r in results if r.confidence > 0.3])  # Threshold for success
        if successful > 0:
            self.stats['successful_requests'] += 1
        else:
            self.stats['failed_requests'] += 1
    
    def get_statistics(self) -> Dict:
        """Get comprehensive API usage statistics."""
        total_requests = self.stats['total_requests']
        if total_requests == 0:
            return {**self.stats, 'success_rate': 0.0, 'cost_per_object': 0.0}
        
        return {
            **self.stats,
            'success_rate': (self.stats['successful_requests'] / total_requests) * 100,
            'cost_per_object': self.stats['total_cost'] / max(1, self.stats['objects_classified']),
            'average_objects_per_batch': self.stats['objects_classified'] / max(1, self.stats['batch_requests'])
        }
    
    def estimate_batch_cost(self, batch_size: int, avg_object_name_length: int = 15) -> float:
        """
        Estimate cost for a batch of classifications.
        
        Args:
            batch_size: Number of objects to classify
            avg_object_name_length: Average length of object names
            
        Returns:
            Estimated cost in USD
        """
        # Rough token estimation
        base_prompt_tokens = 200  # System prompt and instructions
        per_object_tokens = avg_object_name_length + 50  # Object name + response
        total_tokens = base_prompt_tokens + (per_object_tokens * batch_size)
        
        return self._calculate_cost(total_tokens)
    
    def test_connection(self) -> bool:
        """Test connection to OpenAI API."""
        try:
            test_request = ClassificationRequest(
                object_name="test object",
                categories=["Test"],
                request_id="connection_test"
            )
            
            result = self.classify_batch([test_request])
            return result.success_count > 0 or result.error_count == 0
            
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
    
    def reset_statistics(self):
        """Reset all usage statistics."""
        self.stats = {
            'total_requests': 0,
            'successful_requests': 0,
            'failed_requests': 0,
            'total_tokens': 0,
            'total_cost': 0.0,
            'average_response_time': 0.0,
            'batch_requests': 0,
            'objects_classified': 0
        }
        logger.info("LLM statistics reset")


class BatchOptimizer:
    """Optimizes batching strategy for cost and performance."""
    
    def __init__(self, max_batch_size: int = 10):
        self.max_batch_size = max_batch_size
        self.pending_requests: List[ClassificationRequest] = []
        self.last_batch_time = time.time()
        self.batch_timeout = 5.0  # seconds
    
    def add_request(self, request: ClassificationRequest):
        """Add a request to the pending batch."""
        self.pending_requests.append(request)
    
    def should_process_batch(self) -> bool:
        """Determine if the current batch should be processed."""
        return (
            len(self.pending_requests) >= self.max_batch_size or
            (len(self.pending_requests) > 0 and 
             time.time() - self.last_batch_time > self.batch_timeout)
        )
    
    def get_next_batch(self) -> List[ClassificationRequest]:
        """Get the next batch of requests to process."""
        if not self.pending_requests:
            return []
        
        batch = self.pending_requests[:self.max_batch_size]
        self.pending_requests = self.pending_requests[self.max_batch_size:]
        self.last_batch_time = time.time()
        
        return batch
    
    def get_pending_count(self) -> int:
        """Get number of pending requests."""
        return len(self.pending_requests)
    
    def clear_pending(self):
        """Clear all pending requests."""
        self.pending_requests.clear()