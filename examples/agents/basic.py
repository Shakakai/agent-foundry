"""
Basic Math Agent definition using TaskAgent.

This is an example agent demonstrating the AgentFoundry library.
It specializes in solving mathematical problems using tools.

Note: Training, validation, and test datasets are automatically loaded
from the datasets directory (configured via AGENT_DATASETS_DIR env var).
"""
from typing import Any, Union, List, Optional
from pydantic import BaseModel, Field
from agent_foundry import TaskAgent

# Import math tools from the tools.math module
from .tools.math import add, subtract, multiply, divide, power


# Define structured input type for math queries
class MathQuery(BaseModel):
    """Structured input for mathematical problem queries."""
    query: str = Field(description="The mathematical problem or question to solve")


# Define structured output type for math results
class MathResult(BaseModel):
    """Structured output for mathematical problem solving."""
    answer: Union[float, int] = Field(description="The numerical answer to the math problem")
    explanation: str = Field(description="A clear explanation of how the answer was obtained")
    steps: List[str] = Field(
        default_factory=list,
        description="Step-by-step breakdown of the calculation (if applicable)"
    )


def math_agent_metric(
    result_data: MathResult,
    input_data: Optional[MathQuery] = None,
    expected: Any = None,
    trace: Any = None,
    pred: Any = None,
    pred_trace: Any = None,
    pred_name: Optional[str] = None,
    **kwargs
) -> float:
    """
    Custom metric for the math agent that checks if the answer matches the expected value.

    This metric works with structured types (MathResult) and supports DSPy context data
    for tracking costs, timing, and tool usage.

    Args:
        result_data: The agent's result - either a MathResult object or string
        input_data: The input query - either a MathQuery object or string (optional)
        expected: The expected numerical answer
        trace: Full execution trace from DSPy (for context data)
        pred: Prediction object from DSPy
        pred_trace: Predictor-specific trace from DSPy
        pred_name: Name of the predictor being evaluated
        **kwargs: Additional arguments (keywords, query, response for backward compatibility)

    Returns:
        Score between 0.0 and 1.0

    Context Data Usage:
        - Tool calls are expected for math operations
        - Penalties applied for excessive costs or latency
    """
    import re
    from agent_foundry.metrics_context import extract_context

    score = 0.0
    answer = None
    has_explanation = False
    has_steps = False

    # Extract context data if available
    context = None
    if trace is not None or pred is not None:
        context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)

    # Handle structured MathResult (preferred)
    answer = float(result_data.answer) if result_data.answer is not None else None
    has_explanation = len(result_data.explanation) > 5 if result_data.explanation else False
    has_steps = len(result_data.steps) > 0 if result_data.steps else False

    # Compare with expected value
    if expected is not None and answer is not None:
        try:
            expected_val = float(expected)
            if abs(answer - expected_val) < 0.01:  # Allow small floating point differences
                score += 0.7  # Correct answer is worth most of the score
            else:
                # Partial credit if answer is close
                difference = abs(answer - expected_val)
                if difference < abs(expected_val) * 0.1:  # Within 10%
                    score += 0.3
        except (ValueError, TypeError, ZeroDivisionError):
            pass
    elif answer is not None:
        # Found a number but no expected value - give partial credit
        score += 0.3

    # Quality checks
    if has_explanation:
        score += 0.15

    if has_steps:
        score += 0.15

    # Context-based bonuses and penalties
    if context:
        # Bonus for using tools (math agent should use calculation tools)
        tool_count = context.get_tool_call_count()
        if tool_count > 0:
            score += 0.05  # Small bonus for using tools

        # Penalty for excessive cost
        cost = context.get_llm_cost()
        if cost > 0.05:  # More than 5 cents
            score *= 0.95

        # Penalty for slow responses
        latency = context.get_latency_ms()
        if latency > 5000:  # More than 5 seconds
            score *= 0.95

    return min(score, 1.0)


# Define the basic math agent
# The system_prompt and default_model are used when the agent hasn't been optimized yet.
# After optimization, the JSON file in optimize/prompts/ will contain optimized prompts.
basic_agent = TaskAgent(
    agent_name="basic_agent",
    
    # Default configuration (before optimization)
    system_prompt=(
        "You are a helpful math assistant that uses tools to solve mathematical problems.\n\n"
        "IMPORTANT: You MUST use the provided math tools to perform calculations. "
        "Do NOT calculate answers yourself - always use the appropriate tool:\n\n"
        "Available tools:\n"
        "- add(a, b): Add two numbers\n"
        "- subtract(a, b): Subtract b from a\n"
        "- multiply(a, b): Multiply two numbers\n"
        "- divide(a, b): Divide a by b\n"
        "- power(base, exponent): Raise base to the power of exponent\n\n"
        "For complex problems with multiple operations, break them down and use tools "
        "step by step.\n\n"
        "Your response must include:\n"
        "1. answer: The numerical result (as a string)\n"
        "2. explanation: A clear explanation of the solution\n"
        "3. steps: Optional list of calculation steps taken"
    ),
    default_model="openai:gpt-4o-mini",
    
    models=[  # All models to test during optimization
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
        "openai:gpt-5"
    ],
    temperature=0.7,
    max_tokens=2000,
    retries=2,
    
    # Math tools the agent can use
    tools=[add, subtract, multiply, divide, power],
    
    # Structured I/O types
    deps_type=MathQuery,
    result_type=MathResult,
    
    # Optimization settings
    # Note: Datasets are automatically loaded from agents/datasets/basic_agent.json
    optimization_metric=math_agent_metric,
    auto_mode="medium",
)


# Usage examples:
# 
# # Run the agent with structured I/O
# from agent_foundry.agent_runner import run_agent
# 
# # Method 1: Pass query as string (automatic conversion)
# result = await run_agent(basic_agent, "What is 15 + 7?")
# 
# # Method 2: Pass structured input explicitly
# query_input = MathQuery(query="What is 15 + 7?")
# result = await run_agent(basic_agent, "What is 15 + 7?", context=query_input)
# 
# # Access structured output
# print(result.data.answer)        # "22"
# print(result.data.explanation)   # "15 plus 7 equals 22"
# print(result.data.steps)         # ["Used add(15, 7)", "Result is 22"]
#
# # Evaluate the agent
# from agent_foundry.agent_runner import run_eval
# metrics = await run_eval(basic_agent)
# print(f"Average score: {metrics['average_score']:.3f}")
#
# # Optimize the agent
# from agent_foundry.agent_runner import run_optimize
# results = await run_optimize(basic_agent, auto_mode="light")
# print(f"Optimized: {results['basic_agent']['success']}")
