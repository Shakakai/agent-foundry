from typing import Any, Optional, Dict, List
"""
Math tools for agents.

These are pure Python functions that can be used by agents to perform
mathematical operations. All tools follow these principles:
- Pure functions (no side effects)
- Type-annotated for clarity
- Well-documented for LLM understanding
"""


def add(a: float, b: float) -> float:
    """
    Add two numbers.
    
    Args:
        a: First number
        b: Second number
        
    Returns:
        The sum of a and b
        
    Example:
        add(5, 3) -> 8
    """
    return a + b


def subtract(a: float, b: float) -> float:
    """
    Subtract b from a.
    
    Args:
        a: First number
        b: Second number to subtract
        
    Returns:
        The difference a - b
        
    Example:
        subtract(10, 3) -> 7
    """
    return a - b


def multiply(a: float, b: float) -> float:
    """
    Multiply two numbers.
    
    Args:
        a: First number
        b: Second number
        
    Returns:
        The product of a and b
        
    Example:
        multiply(4, 5) -> 20
    """
    return a * b


def divide(a: float, b: float) -> float:
    """
    Divide a by b.
    
    Args:
        a: Numerator
        b: Denominator
        
    Returns:
        The quotient a / b
        
    Raises:
        ValueError: If b is zero
        
    Example:
        divide(10, 2) -> 5.0
    """
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b


def power(base: float, exponent: float) -> float:
    """
    Raise base to the power of exponent.
    
    Args:
        base: The base number
        exponent: The exponent
        
    Returns:
        base raised to the power of exponent
        
    Example:
        power(2, 3) -> 8
    """
    return base ** exponent

