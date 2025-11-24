from typing import Any, Optional, Dict, List
"""
Tools module for example agents.

This module provides various tools that agents can use to perform their tasks.
Tools are organized by domain:
- math: Basic mathematical operations
- code_reviewer: Code analysis and review tools
- customer_support: Customer service and support tools
- data_analyst: Data analysis and statistics tools

All tools are pure functions with type annotations and comprehensive documentation.
"""

# Import commonly used tools for convenience
from .math import add, subtract, multiply, divide, power

__all__ = [
    # Math tools (most commonly used)
    "add",
    "subtract",
    "multiply",
    "divide",
    "power",
]

