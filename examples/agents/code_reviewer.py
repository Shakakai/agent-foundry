"""
Code Review Agent definition using TaskAgent.

This example demonstrates an agent specialized in code review tasks,
including identifying bugs, suggesting improvements, and assessing code quality.

This showcases AgentFoundry's versatility in software development workflows.
"""
from typing import Optional, Any, Literal
from pydantic import BaseModel, Field
from agent_foundry import TaskAgent

# Import code review tools
from .tools.code_reviewer import (
    check_complexity,
    detect_common_issues,
    check_naming_conventions,
    estimate_test_coverage,
    check_security_issues,
    suggest_refactoring
)


# Define structured input type for code review
class CodeReviewQuery(BaseModel):
    """Structured input for code review requests."""
    code: str = Field(description="The code to review")
    language: str = Field(
        default="python",
        description="Programming language of the code"
    )
    review_focus: Optional[str] = Field(
        default=None,
        description="Specific aspects to focus on (e.g., security, performance, style)"
    )


# Define structured output type for code review results
class CodeReviewResult(BaseModel):
    """Structured output for code review results."""
    overall_assessment: str = Field(
        description="High-level assessment of the code quality"
    )
    issues: list[dict[str, str]] = Field(
        default_factory=list,
        description="List of issues found, each with 'severity', 'description', and 'line' (if applicable)"
    )
    suggestions: list[str] = Field(
        default_factory=list,
        description="Improvement suggestions"
    )
    strengths: list[str] = Field(
        default_factory=list,
        description="Positive aspects of the code"
    )
    quality_score: int = Field(
        ge=1,
        le=10,
        description="Code quality score from 1-10"
    )


def code_review_metric(
    result_data: CodeReviewResult,
    input_data: Optional[CodeReviewQuery] = None,
    expected: Any = None,
    **kwargs
) -> float:
    """
    Custom metric for the code review agent.

    Evaluates the quality of code reviews based on:
    - Comprehensive overall assessment
    - Identified issues with details
    - Constructive suggestions
    - Balanced feedback (strengths and issues)
    - Reasonable quality scoring

    Args:
        result_data: The agent's review result
        input_data: The input code review request (optional)
        expected: Expected findings or keywords (optional)
        **kwargs: Additional arguments

    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0

    # Check overall assessment quality (25% of score)
    if result_data.overall_assessment and len(result_data.overall_assessment) > 30:
        score += 0.25
    elif result_data.overall_assessment:
        score += 0.1

    # Check issues identification (30% of score)
    if result_data.issues:
        score += 0.15
        # Bonus for detailed issues
        if all(
            isinstance(issue, dict) and
            'severity' in issue and
            'description' in issue
            for issue in result_data.issues
        ):
            score += 0.15

    # Check suggestions quality (20% of score)
    if result_data.suggestions and len(result_data.suggestions) > 0:
        score += 0.1
        if len(result_data.suggestions) >= 2:
            score += 0.1

    # Check for balanced feedback (15% of score)
    if result_data.strengths and len(result_data.strengths) > 0:
        score += 0.15

    # Check quality score validity (10% of score)
    if 1 <= result_data.quality_score <= 10:
        score += 0.1

    return min(score, 1.0)


# Define the code reviewer agent
code_reviewer_agent = TaskAgent(
    agent_name="code_reviewer_agent",

    # System prompt for code review tasks
    system_prompt=(
        "You are an expert software engineer conducting code reviews.\n\n"
        "You have access to automated analysis tools:\n"
        "- check_complexity: Analyze cyclomatic complexity and code structure\n"
        "- detect_common_issues: Find anti-patterns and common mistakes\n"
        "- check_naming_conventions: Verify naming standards compliance\n"
        "- estimate_test_coverage: Assess test coverage and quality\n"
        "- check_security_issues: Identify security vulnerabilities\n"
        "- suggest_refactoring: Find refactoring opportunities\n\n"
        "When reviewing code:\n"
        "1. Use tools to perform automated analysis first\n"
        "2. Identify bugs, security issues, and potential problems\n"
        "3. Suggest improvements for readability, performance, and maintainability\n"
        "4. Recognize good practices and strengths in the code\n"
        "5. Be constructive and specific in your feedback\n"
        "6. Consider the programming language's idioms and best practices\n\n"
        "Your response must include:\n"
        "- overall_assessment: High-level summary including tool findings\n"
        "- issues: List of problems found (severity: 'critical', 'major', 'minor')\n"
        "- suggestions: Specific improvement recommendations\n"
        "- strengths: Positive aspects of the code\n"
        "- quality_score: Overall score from 1 (poor) to 10 (excellent)"
    ),
    default_model="openai:gpt-4o",  # Use more capable model for code review

    models=[
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
    ],
    temperature=0.3,  # Low temperature for consistent, focused reviews
    max_tokens=4000,
    retries=2,

    # Code analysis tools
    tools=[
        check_complexity,
        detect_common_issues,
        check_naming_conventions,
        estimate_test_coverage,
        check_security_issues,
        suggest_refactoring
    ],

    # Structured I/O types
    deps_type=CodeReviewQuery,
    result_type=CodeReviewResult,

    # Optimization settings
    optimization_metric=code_review_metric,
    auto_mode="medium",
)


# Usage example:
#
# from agent_foundry.agent_runner import run_agent
# from examples.agents.code_reviewer import code_reviewer_agent, CodeReviewQuery
#
# code_to_review = '''
# def calculate_average(numbers):
#     sum = 0
#     for num in numbers:
#         sum += num
#     return sum / len(numbers)
# '''
#
# # Run with string query
# result = await run_agent(
#     code_reviewer_agent,
#     f"Please review this Python code:\n\n{code_to_review}"
# )
#
# # Or use structured input
# query = CodeReviewQuery(
#     code=code_to_review,
#     language="python",
#     review_focus="potential bugs and edge cases"
# )
# result = await run_agent(code_reviewer_agent, "Review this code", context=query)
#
# # Access structured output
# print("Assessment:", result.data.overall_assessment)
# print("Issues:", result.data.issues)
# print("Suggestions:", result.data.suggestions)
# print("Quality Score:", result.data.quality_score)
