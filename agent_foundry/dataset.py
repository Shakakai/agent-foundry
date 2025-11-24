"""
Training and validation datasets for math agent optimization.

Simple math problems for testing the agent's ability to use tools.
"""
from typing import List, Dict, Any


def get_training_examples() -> List[Dict[str, Any]]:
    """
    Get training examples for prompt optimization.
    
    Each example should have:
    - query: The math question
    - expected: The expected answer
    - keywords: Keywords that should appear in the response
    
    Returns:
        List of training examples (simple math problems)
    """
    return [
        {
            "query": "What is 5 + 3?",
            "expected": "8",
            "keywords": ["8"],
            "context": None
        },
        {
            "query": "Calculate 12 - 4",
            "expected": "8",
            "keywords": ["8"],
            "context": None
        },
        {
            "query": "What is 7 times 6?",
            "expected": "42",
            "keywords": ["42"],
            "context": None
        },
        {
            "query": "Divide 20 by 4",
            "expected": "5",
            "keywords": ["5"],
            "context": None
        },
        {
            "query": "What is 2 to the power of 5?",
            "expected": "32",
            "keywords": ["32"],
            "context": None
        },
        {
            "query": "Add 15 and 27",
            "expected": "42",
            "keywords": ["42"],
            "context": None
        },
        {
            "query": "Subtract 8 from 25",
            "expected": "17",
            "keywords": ["17"],
            "context": None
        },
        {
            "query": "Multiply 9 by 3",
            "expected": "27",
            "keywords": ["27"],
            "context": None
        },
        {
            "query": "What is 100 divided by 5?",
            "expected": "20",
            "keywords": ["20"],
            "context": None
        },
        {
            "query": "Calculate 3 raised to the power of 4",
            "expected": "81",
            "keywords": ["81"],
            "context": None
        }
    ]


def get_validation_examples() -> List[Dict[str, Any]]:
    """
    Get validation examples for evaluating optimized prompts.
    
    Returns:
        List of validation examples (math problems)
    """
    return [
        {
            "query": "What is 14 + 8?",
            "expected": "22",
            "keywords": ["22"],
            "context": None
        },
        {
            "query": "Calculate 50 - 17",
            "expected": "33",
            "keywords": ["33"],
            "context": None
        },
        {
            "query": "What is 8 times 7?",
            "expected": "56",
            "keywords": ["56"],
            "context": None
        },
        {
            "query": "Divide 45 by 9",
            "expected": "5",
            "keywords": ["5"],
            "context": None
        },
        {
            "query": "What is 5 to the power of 3?",
            "expected": "125",
            "keywords": ["125"],
            "context": None
        }
    ]


def get_test_examples() -> List[Dict[str, Any]]:
    """
    Get test examples for final evaluation.
    
    Returns:
        List of test examples (math problems)
    """
    return [
        {
            "query": "What is 25 + 18?",
            "expected": "43",
            "keywords": ["43"],
            "context": None
        },
        {
            "query": "Calculate 60 - 23",
            "expected": "37",
            "keywords": ["37"],
            "context": None
        },
        {
            "query": "What is 11 times 4?",
            "expected": "44",
            "keywords": ["44"],
            "context": None
        },
        {
            "query": "Divide 72 by 8",
            "expected": "9",
            "keywords": ["9"],
            "context": None
        },
        {
            "query": "What is 4 to the power of 2?",
            "expected": "16",
            "keywords": ["16"],
            "context": None
        }
    ]

