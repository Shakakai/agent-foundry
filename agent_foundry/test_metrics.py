"""
Test script for evaluation metrics.

Run with: uv run python -m optimize.test_metrics
"""
from agent_foundry.metrics import (
    evaluate_response_quality,
    evaluate_conciseness,
    evaluate_relevance,
    composite_metric
)


def test_response_quality():
    """Test response quality metrics."""
    print("\n" + "=" * 60)
    print("Testing Response Quality Metrics")
    print("=" * 60)
    
    test_cases = [
        {
            "response": "Machine learning is a subset of AI that enables systems to learn from data.",
            "expected": None,
            "description": "Good quality response"
        },
        {
            "response": "ML",
            "expected": None,
            "description": "Too short response"
        },
        {
            "response": "MACHINE LEARNING IS AWESOME!!!",
            "expected": None,
            "description": "All caps response"
        },
        {
            "response": "Machine learning is a method where computers learn patterns from data without being explicitly programmed.",
            "expected": "Machine learning allows computers to learn from data",
            "description": "Response with expected output"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        score = evaluate_response_quality(test["response"], test["expected"])
        print(f"\nTest {i}: {test['description']}")
        print(f"Response: {test['response'][:50]}...")
        print(f"Score: {score:.2f}")


def test_conciseness():
    """Test conciseness metrics."""
    print("\n" + "=" * 60)
    print("Testing Conciseness Metrics")
    print("=" * 60)
    
    test_cases = [
        {
            "response": "A" * 200,
            "ideal_length": 200,
            "description": "Perfect length"
        },
        {
            "response": "A" * 50,
            "ideal_length": 200,
            "description": "Too short"
        },
        {
            "response": "A" * 500,
            "ideal_length": 200,
            "description": "Too long"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        score = evaluate_conciseness(test["response"], test["ideal_length"])
        print(f"\nTest {i}: {test['description']}")
        print(f"Length: {len(test['response'])} (ideal: {test['ideal_length']})")
        print(f"Score: {score:.2f}")


def test_relevance():
    """Test relevance metrics."""
    print("\n" + "=" * 60)
    print("Testing Relevance Metrics")
    print("=" * 60)
    
    test_cases = [
        {
            "response": "Machine learning uses algorithms to find patterns in data and make predictions.",
            "query": "What is machine learning?",
            "keywords": ["algorithm", "data", "pattern"],
            "description": "Highly relevant"
        },
        {
            "response": "The weather today is sunny and warm.",
            "query": "What is machine learning?",
            "keywords": ["algorithm", "data", "pattern"],
            "description": "Not relevant"
        },
        {
            "response": "Machine learning is a type of artificial intelligence.",
            "query": "What is machine learning?",
            "keywords": None,
            "description": "Relevant without keywords"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        score = evaluate_relevance(
            test["response"],
            test["query"],
            test["keywords"]
        )
        print(f"\nTest {i}: {test['description']}")
        print(f"Query: {test['query']}")
        print(f"Response: {test['response'][:50]}...")
        print(f"Score: {score:.2f}")


def test_composite():
    """Test composite metrics."""
    print("\n" + "=" * 60)
    print("Testing Composite Metrics")
    print("=" * 60)
    
    test_cases = [
        {
            "response": "Machine learning is a subset of AI that uses algorithms to learn patterns from data and make predictions.",
            "query": "What is machine learning?",
            "keywords": ["algorithm", "data", "pattern", "learn"],
            "description": "High quality response"
        },
        {
            "response": "ML is AI.",
            "query": "What is machine learning?",
            "keywords": ["algorithm", "data", "pattern", "learn"],
            "description": "Too brief"
        },
        {
            "response": "The fundamental principles underlying machine learning methodologies encompass a comprehensive array of algorithmic approaches, statistical frameworks, and computational paradigms that collectively facilitate the extraction of meaningful patterns and actionable insights from vast repositories of structured and unstructured data through iterative learning processes.",
            "query": "What is machine learning?",
            "keywords": ["algorithm", "data", "pattern", "learn"],
            "description": "Too verbose"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        score = composite_metric(
            response=test["response"],
            query=test["query"],
            keywords=test["keywords"]
        )
        print(f"\nTest {i}: {test['description']}")
        print(f"Query: {test['query']}")
        print(f"Response: {test['response'][:60]}...")
        print(f"Composite Score: {score:.2f}")


def main():
    """Run all metric tests."""
    print("\n" + "=" * 60)
    print("Evaluation Metrics Test Suite")
    print("=" * 60)
    
    test_response_quality()
    test_conciseness()
    test_relevance()
    test_composite()
    
    print("\n" + "=" * 60)
    print("All Tests Complete!")
    print("=" * 60)
    print()
    print("These metrics are used to evaluate agent responses during optimization.")
    print("Customize them in optimize/metrics.py to match your specific use case.")
    print()


if __name__ == "__main__":
    main()

