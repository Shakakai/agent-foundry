"""
Tests for evaluation metrics.
"""
import pytest
from agent_foundry.metrics import (
    evaluate_response_quality,
    evaluate_conciseness,
    evaluate_relevance,
    composite_metric
)


def test_evaluate_response_quality():
    """Test response quality evaluation."""
    # Good quality response
    score = evaluate_response_quality(
        "Machine learning is a subset of AI that enables systems to learn from data.",
        expected=None
    )
    assert score > 0.5
    
    # Poor quality response
    score = evaluate_response_quality("ML", expected=None)
    assert score < 0.5
    
    # Response with expected output
    score = evaluate_response_quality(
        "Machine learning allows computers to learn from data",
        expected="Machine learning is about learning from data"
    )
    assert score > 0.5


def test_evaluate_conciseness():
    """Test conciseness evaluation."""
    # Perfect length
    score = evaluate_conciseness("A" * 200, ideal_length=200)
    assert score == 1.0
    
    # Too short
    score = evaluate_conciseness("A" * 50, ideal_length=200)
    assert score < 1.0
    
    # Too long
    score = evaluate_conciseness("A" * 500, ideal_length=200)
    assert score < 1.0
    
    # Empty response
    score = evaluate_conciseness("", ideal_length=200)
    assert score == 0.0


def test_evaluate_relevance():
    """Test relevance evaluation."""
    # Highly relevant
    score = evaluate_relevance(
        "Machine learning uses algorithms to find patterns in data.",
        "What is machine learning?",
        keywords=["algorithm", "data", "pattern"]
    )
    assert score > 0.6  # Adjusted threshold for realistic scoring
    
    # Not relevant
    score = evaluate_relevance(
        "The weather today is sunny.",
        "What is machine learning?",
        keywords=["algorithm", "data"]
    )
    assert score < 0.3
    
    # No keywords provided
    score = evaluate_relevance(
        "Machine learning is a type of AI.",
        "What is machine learning?",
        keywords=None
    )
    assert score > 0.5


def test_composite_metric():
    """Test composite metric calculation."""
    # Good response
    score = composite_metric(
        response="Machine learning is a subset of AI that uses algorithms to learn patterns from data.",
        query="What is machine learning?",
        keywords=["algorithm", "data", "learn"]
    )
    assert 0.6 < score <= 1.0
    
    # Poor response
    score = composite_metric(
        response="ML",
        query="What is machine learning?",
        keywords=["algorithm", "data"]
    )
    assert score < 0.5
    
    # No query or keywords
    score = composite_metric(
        response="A reasonable length response with proper punctuation.",
        query="",
        keywords=None
    )
    assert 0.0 <= score <= 1.0


def test_metric_ranges():
    """Test that all metrics return values in [0, 1] range."""
    test_cases = [
        ("Good response.", "query", ["keyword"]),
        ("", "query", []),
        ("A" * 1000, "test", ["test"]),
    ]
    
    for response, query, keywords in test_cases:
        score = composite_metric(response, query, keywords=keywords)
        assert 0.0 <= score <= 1.0, f"Score {score} out of range for: {response[:50]}"

