"""
Data Analysis Agent definition using TaskAgent.

This example demonstrates an agent specialized in data analysis tasks,
including statistical analysis, data transformations, and insights generation.

This agent showcases AgentFoundry's ability to work with complex, domain-specific tasks.
"""
from typing import Optional, Any
from pydantic import BaseModel, Field
from agent_foundry import TaskAgent

# Import analysis tools
from .tools.data_analyst import (
    calculate_statistics,
    calculate_trend,
    detect_outliers,
    compare_periods,
    calculate_correlation,
    segment_data
)


# Define structured input type for data analysis queries
class DataAnalysisQuery(BaseModel):
    """Structured input for data analysis requests."""
    query: str = Field(description="The data analysis question or task to perform")
    dataset_context: Optional[str] = Field(
        default=None,
        description="Optional context about the dataset being analyzed"
    )


# Define structured output type for analysis results
class DataAnalysisResult(BaseModel):
    """Structured output for data analysis results."""
    insights: list[str] = Field(
        description="Key insights discovered from the analysis"
    )
    methodology: str = Field(
        description="The analytical approach and methods used"
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Actionable recommendations based on the analysis"
    )
    confidence_level: str = Field(
        default="medium",
        description="Confidence level in the analysis (low/medium/high)"
    )


def data_analysis_metric(
    result_data: DataAnalysisResult,
    input_data: Optional[DataAnalysisQuery] = None,
    expected: Any = None,
    **kwargs
) -> float:
    """
    Custom metric for the data analysis agent.

    Evaluates the quality of data analysis based on:
    - Presence and quality of insights
    - Clear methodology
    - Actionable recommendations
    - Appropriate confidence assessment

    Args:
        result_data: The agent's analysis result
        input_data: The input query (optional)
        expected: Expected keywords or themes in the analysis (optional)
        **kwargs: Additional arguments

    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0

    # Check insights quality (40% of score)
    if result_data.insights and len(result_data.insights) > 0:
        score += 0.2
        if len(result_data.insights) >= 3:
            score += 0.1
        if all(len(insight) > 20 for insight in result_data.insights):
            score += 0.1

    # Check methodology (30% of score)
    if result_data.methodology and len(result_data.methodology) > 50:
        score += 0.3
    elif result_data.methodology:
        score += 0.15

    # Check recommendations (20% of score)
    if result_data.recommendations and len(result_data.recommendations) > 0:
        score += 0.1
        if len(result_data.recommendations) >= 2:
            score += 0.1

    # Check confidence assessment (10% of score)
    valid_confidence = result_data.confidence_level in ["low", "medium", "high"]
    if valid_confidence:
        score += 0.1

    return min(score, 1.0)


# Define the data analyst agent
data_analyst_agent = TaskAgent(
    agent_name="data_analyst_agent",

    # System prompt for data analysis tasks
    system_prompt=(
        "You are an expert data analyst skilled in statistical analysis, "
        "data interpretation, and generating actionable insights.\n\n"
        "You have access to powerful analysis tools:\n"
        "- calculate_statistics: Get mean, median, std_dev, min, max for datasets\n"
        "- calculate_trend: Determine trend direction and magnitude\n"
        "- detect_outliers: Find anomalous data points\n"
        "- compare_periods: Compare statistics between time periods\n"
        "- calculate_correlation: Measure relationship between variables\n"
        "- segment_data: Break data into segments for analysis\n\n"
        "When analyzing data:\n"
        "1. Use tools to calculate precise statistics and metrics\n"
        "2. Provide clear, specific insights based on the data\n"
        "3. Explain your methodology and analytical approach\n"
        "4. Offer actionable recommendations when appropriate\n"
        "5. Be honest about confidence levels and limitations\n\n"
        "Your response must include:\n"
        "- insights: A list of key findings\n"
        "- methodology: Your analytical approach (mention tools used)\n"
        "- recommendations: Actionable next steps\n"
        "- confidence_level: Your confidence in the analysis (low/medium/high)"
    ),
    default_model="openai:gpt-4o-mini",

    models=[
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
    ],
    temperature=0.5,  # Lower temperature for more consistent analysis
    max_tokens=3000,
    retries=2,

    # Data analysis tools
    tools=[
        calculate_statistics,
        calculate_trend,
        detect_outliers,
        compare_periods,
        calculate_correlation,
        segment_data
    ],

    # Structured I/O types
    deps_type=DataAnalysisQuery,
    result_type=DataAnalysisResult,

    # Optimization settings
    optimization_metric=data_analysis_metric,
    auto_mode="medium",
)


# Usage example:
#
# from agent_foundry.agent_runner import run_agent
# from examples.agents.data_analyst import data_analyst_agent, DataAnalysisQuery
#
# # Run with string query
# result = await run_agent(
#     data_analyst_agent,
#     "Analyze the trend of declining user engagement over the past 6 months"
# )
#
# # Access structured output
# print("Insights:", result.data.insights)
# print("Methodology:", result.data.methodology)
# print("Recommendations:", result.data.recommendations)
# print("Confidence:", result.data.confidence_level)
