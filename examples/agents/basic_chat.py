"""
Basic Chat Math Agent definition using ChatAgent.

This is a conversational math agent that can solve mathematical problems
through interactive dialogue. It maintains conversation history and provides
friendly, helpful responses while using tools for calculations.

This demonstrates ChatAgent's ability to:
- Maintain conversation context across multiple turns
- Use tools within a chat interface
- Provide natural, conversational responses
"""
from typing import Any, Optional, Union
from pydantic import BaseModel, Field
from agent_foundry import ChatAgent

# Import math tools from the local tools module
from .tools import add, subtract, multiply, divide, power


# Define optional structured output type for chat responses
class MathChatResponse(BaseModel):
    """Optional structured output for math chat responses."""
    response: str = Field(description="The conversational response to the user")
    calculation_performed: bool = Field(
        default=False,
        description="Whether a calculation was performed in this response"
    )
    result: Optional[Union[float, int]] = Field(
        default=None,
        description="The numerical result if a calculation was performed"
    )


def math_chat_metric(
    result_data: MathChatResponse,
    input_data: Optional[Any] = None,
    expected: Any = None,
    **kwargs
) -> float:
    """
    Custom metric for the math chat agent.

    Evaluates chat response quality based on:
    - Presence of a response
    - Helpful and conversational tone
    - Correct calculations when performed
    - Accurate result tracking

    Args:
        result_data: The agent's chat response
        input_data: The input message (optional)
        expected: Expected numerical result (optional)
        **kwargs: Additional arguments

    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0

    # Check response quality (40% of score)
    if result_data.response and len(result_data.response) > 10:
        score += 0.2
        # Check for conversational indicators
        conversational_words = ["let", "help", "calculate", "result", "answer", "equals"]
        if any(word in result_data.response.lower() for word in conversational_words):
            score += 0.2

    # Check calculation tracking (30% of score)
    if result_data.calculation_performed:
        score += 0.15
        if result_data.result is not None:
            score += 0.15

    # Check accuracy if expected value provided (30% of score)
    if expected is not None and result_data.result is not None:
        try:
            expected_val = float(expected)
            actual_val = float(result_data.result)
            if abs(actual_val - expected_val) < 0.01:
                score += 0.3
            elif abs(actual_val - expected_val) < abs(expected_val) * 0.1:
                score += 0.15
        except (ValueError, TypeError, ZeroDivisionError):
            pass

    return min(score, 1.0)


# Define the basic chat math agent
basic_chat_agent = ChatAgent(
    agent_name="basic_chat_agent",

    # System prompt for conversational math assistance
    system_prompt=(
        "You are a friendly and helpful math tutor assistant. You help users solve "
        "mathematical problems through natural conversation.\n\n"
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
        "Your conversational style:\n"
        "1. Be warm and encouraging\n"
        "2. Explain your calculations clearly\n"
        "3. Build on previous conversation context\n"
        "4. Ask clarifying questions if needed\n"
        "5. Celebrate correct answers and gently guide when helping\n\n"
        "Your response should include:\n"
        "- response: Your conversational message to the user\n"
        "- calculation_performed: True if you used any math tools\n"
        "- result: The numerical result (if you performed a calculation)"
    ),
    default_model="openai:gpt-4o-mini",

    models=[
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
    ],
    temperature=0.8,  # Higher temperature for more natural conversation
    max_tokens=2000,
    retries=2,

    # Math tools the agent can use
    tools=[add, subtract, multiply, divide, power],

    # Optional structured output for tracking calculations
    result_type=MathChatResponse,

    # Optimization settings
    optimization_metric=math_chat_metric,
    auto_mode="medium",
)


# Usage examples:
#
# Interactive chat session:
# from agent_foundry.agent_runner import run_chat_agent
#
# # Start a conversation
# message_history = []
#
# # First turn
# result = await run_chat_agent(basic_chat_agent, "Hi! Can you help me with math?")
# print(result.data.response)
# message_history = result.all_messages()
#
# # Continue conversation with history
# result = await run_chat_agent(
#     basic_chat_agent,
#     "What's 15 plus 7?",
#     message_history=message_history
# )
# print(result.data.response)
# print(f"Result: {result.data.result}")
# message_history = result.all_messages()
#
# # Ask follow-up question
# result = await run_chat_agent(
#     basic_chat_agent,
#     "Now multiply that by 3",
#     message_history=message_history
# )
# print(result.data.response)
