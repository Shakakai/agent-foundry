"""
Evaluation metrics for agent optimization.

These metrics support DSPy context data including:
- LLM request costs and token usage
- Request/response timing
- Tool call information
- Model metadata
"""
import re
from typing import Any, Dict, Optional
from .metrics_context import MetricsContext, extract_context


def evaluate_response_quality(response: str, expected: Any = None) -> float:
    """
    Evaluate the quality of a response based on various heuristics.
    
    Args:
        response: The agent's response
        expected: Optional expected output for comparison
        
    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0
    
    # Basic quality checks
    if len(response) > 10:  # Has substantial content
        score += 0.2
    
    if len(response.split()) > 5:  # Has multiple words
        score += 0.2
    
    # Check for complete sentences
    if response.strip().endswith(('.', '!', '?')):
        score += 0.15
    
    # Check for professional language (not all caps, has proper punctuation)
    if not response.isupper() and any(c in response for c in '.,;'):
        score += 0.15
    
    # If expected output is provided, use similarity
    if expected is not None:
        expected_str = str(expected)
        # Simple word overlap metric
        response_words = set(response.lower().split())
        expected_words = set(expected_str.lower().split())
        if len(expected_words) > 0:
            overlap = len(response_words & expected_words) / len(expected_words)
            score += 0.3 * overlap
    else:
        # Without expected output, give moderate score
        score += 0.3
    
    return min(score, 1.0)


def evaluate_conciseness(response: str, ideal_length: int = 200) -> float:
    """
    Evaluate how concise a response is relative to an ideal length.
    
    Args:
        response: The agent's response
        ideal_length: Ideal character length
        
    Returns:
        Score between 0.0 and 1.0
    """
    length = len(response)
    
    if length == 0:
        return 0.0
    
    # Calculate how close to ideal length
    ratio = min(length, ideal_length) / max(length, ideal_length)
    
    return ratio


def evaluate_relevance(response: str, query: str, keywords: list = None) -> float:
    """
    Evaluate how relevant the response is to the query.
    
    Args:
        response: The agent's response
        query: The original query
        keywords: Optional list of expected keywords
        
    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0
    
    response_lower = response.lower()
    query_lower = query.lower()
    
    # Check for query term presence
    query_words = set(query_lower.split())
    response_words = set(response_lower.split())
    
    if len(query_words) > 0:
        overlap = len(query_words & response_words) / len(query_words)
        score += 0.5 * overlap
    
    # Check for expected keywords if provided
    if keywords:
        keyword_count = sum(1 for kw in keywords if kw.lower() in response_lower)
        score += 0.5 * (keyword_count / len(keywords))
    else:
        score += 0.5  # Give benefit of doubt if no keywords provided
    
    return min(score, 1.0)


def composite_metric(
    result_data: Any = None,
    input_data: Any = None,
    expected: Any = None,
    response: str = None,
    query: str = "",
    keywords: list = None,
    trace: Any = None,
    pred: Any = None,
    pred_trace: Any = None,
    pred_name: Optional[str] = None,
    context: Optional[MetricsContext] = None,
    **kwargs
) -> float:
    """
    Composite metric combining multiple evaluation dimensions.

    Supports both new signature (result_data, input_data) and old signature (response, query)
    for backward compatibility. Now includes DSPy context data access.

    Args:
        result_data: The agent's result (new signature) - can be structured type or string
        input_data: The input query (new signature) - can be structured type or string
        expected: Optional expected output
        response: The agent's response string (old signature, for backward compatibility)
        query: The original query string (old signature, for backward compatibility)
        keywords: Optional list of expected keywords
        trace: Full execution trace from DSPy
        pred: Prediction object from DSPy
        pred_trace: Predictor-specific trace from DSPy
        pred_name: Name of the predictor being evaluated
        context: Pre-extracted MetricsContext (optional, will be created if not provided)
        **kwargs: Additional arguments

    Returns:
        Score between 0.0 and 1.0

    Example with context:
        def my_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
            score = composite_metric(
                result_data=pred.response,
                input_data=gold.query,
                expected=gold.expected,
                trace=trace,
                pred=pred,
                pred_trace=pred_trace,
                pred_name=pred_name
            )
            return score
    """
    # Extract or use provided context
    if context is None and (trace is not None or pred is not None):
        context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)

    # Handle both new and old signatures
    if result_data is not None:
        # New signature - convert to string if needed
        response_str = str(result_data) if not isinstance(result_data, str) else result_data
    elif response is not None:
        # Old signature
        response_str = response
    else:
        return 0.0

    if input_data is not None:
        query_str = str(input_data) if not isinstance(input_data, str) else input_data
    else:
        query_str = query

    quality_score = evaluate_response_quality(response_str, expected)
    conciseness_score = evaluate_conciseness(response_str)
    relevance_score = evaluate_relevance(response_str, query_str, keywords) if query_str else 1.0

    # Weighted average
    weights = {
        'quality': 0.4,
        'conciseness': 0.3,
        'relevance': 0.3
    }

    composite = (
        weights['quality'] * quality_score +
        weights['conciseness'] * conciseness_score +
        weights['relevance'] * relevance_score
    )

    # Optional: Apply penalties based on context data
    if context:
        # Penalty for very high costs (optional)
        cost = context.get_llm_cost()
        if cost > 0.10:  # More than 10 cents per evaluation
            composite *= 0.95  # 5% penalty for expensive evaluations

        # Penalty for slow responses (optional)
        latency = context.get_latency_ms()
        if latency > 10000:  # More than 10 seconds
            composite *= 0.90  # 10% penalty for very slow responses

    return composite

