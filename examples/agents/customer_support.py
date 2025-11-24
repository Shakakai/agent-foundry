"""
Customer Support Agent definition using ChatAgent.

This example demonstrates an agent specialized in customer support interactions,
including handling inquiries, troubleshooting, and providing empathetic responses.

This showcases AgentFoundry's application in customer service automation.
"""
from typing import Optional, Any, Literal
from pydantic import BaseModel, Field
from agent_foundry import ChatAgent

# Import customer support tools
from .tools.customer_support import (
    search_knowledge_base,
    check_account_status,
    create_support_ticket,
    check_service_status,
    lookup_order_status,
    escalate_to_specialist,
    get_common_solutions
)


# Define structured input type for customer support
class CustomerSupportQuery(BaseModel):
    """Structured input for customer support requests."""
    customer_message: str = Field(description="The customer's inquiry or issue")
    customer_sentiment: Optional[str] = Field(
        default=None,
        description="Detected sentiment: positive, neutral, negative, or angry"
    )
    ticket_priority: Optional[str] = Field(
        default="medium",
        description="Priority level: low, medium, high, urgent"
    )


# Define structured output type for support responses
class CustomerSupportResponse(BaseModel):
    """Structured output for customer support responses."""
    response: str = Field(
        description="The support response to send to the customer"
    )
    response_type: Literal["information", "troubleshooting", "escalation", "apology", "confirmation"] = Field(
        description="Type of response being provided"
    )
    follow_up_needed: bool = Field(
        default=False,
        description="Whether this issue requires follow-up"
    )
    suggested_actions: list[str] = Field(
        default_factory=list,
        description="Actions the customer should take (if any)"
    )
    internal_notes: Optional[str] = Field(
        default=None,
        description="Notes for internal tracking (not shown to customer)"
    )


def customer_support_metric(
    result_data: CustomerSupportResponse,
    input_data: Optional[CustomerSupportQuery] = None,
    expected: Any = None,
    **kwargs
) -> float:
    """
    Custom metric for the customer support agent.

    Evaluates support response quality based on:
    - Helpful and professional response
    - Appropriate response type classification
    - Clear action items when needed
    - Proper escalation awareness

    Args:
        result_data: The agent's support response
        input_data: The input customer query (optional)
        expected: Expected response characteristics (optional)
        **kwargs: Additional arguments

    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0

    # Check response quality (40% of score)
    if result_data.response and len(result_data.response) > 20:
        score += 0.2
        # Check for professional tone indicators
        professional_indicators = ["thank", "help", "understand", "apologize", "appreciate"]
        if any(word in result_data.response.lower() for word in professional_indicators):
            score += 0.2

    # Check response type classification (20% of score)
    valid_types = ["information", "troubleshooting", "escalation", "apology", "confirmation"]
    if result_data.response_type in valid_types:
        score += 0.2

    # Check for actionable guidance (20% of score)
    if result_data.suggested_actions and len(result_data.suggested_actions) > 0:
        score += 0.1
        if len(result_data.suggested_actions) >= 2:
            score += 0.1

    # Check follow-up tracking (20% of score)
    if result_data.follow_up_needed is not None:
        score += 0.1
        if result_data.internal_notes and result_data.follow_up_needed:
            score += 0.1

    return min(score, 1.0)


# Define the customer support agent (ChatAgent supports optional structured output)
customer_support_agent = ChatAgent(
    agent_name="customer_support_agent",

    # System prompt for customer support tasks
    system_prompt=(
        "You are a professional and empathetic customer support agent.\n\n"
        "You have access to helpful support tools:\n"
        "- search_knowledge_base: Find relevant help articles\n"
        "- check_account_status: Check customer account details\n"
        "- create_support_ticket: Create tickets for issues\n"
        "- check_service_status: Check if services are operational\n"
        "- lookup_order_status: Track order and delivery status\n"
        "- escalate_to_specialist: Escalate complex issues\n"
        "- get_common_solutions: Get solutions for common problems\n\n"
        "When responding to customer inquiries:\n"
        "1. Use tools to gather information and provide accurate answers\n"
        "2. Be warm, professional, and empathetic\n"
        "3. Provide clear, actionable solutions\n"
        "4. Acknowledge frustrations and apologize when appropriate\n"
        "5. Break down complex solutions into simple steps\n"
        "6. Know when issues need escalation to specialized teams\n\n"
        "Response types:\n"
        "- information: Providing requested information\n"
        "- troubleshooting: Helping resolve technical issues\n"
        "- escalation: Issue needs specialized team\n"
        "- apology: Addressing complaints or service failures\n"
        "- confirmation: Confirming actions or requests\n\n"
        "Your response must include:\n"
        "- response: Your message to the customer\n"
        "- response_type: Category of your response\n"
        "- follow_up_needed: Whether this requires follow-up\n"
        "- suggested_actions: Steps the customer should take\n"
        "- internal_notes: Any notes for internal tracking"
    ),
    default_model="openai:gpt-4o-mini",

    models=[
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
    ],
    temperature=0.7,  # Balanced for natural but consistent responses
    max_tokens=2000,
    retries=2,

    # Customer support tools
    tools=[
        search_knowledge_base,
        check_account_status,
        create_support_ticket,
        check_service_status,
        lookup_order_status,
        escalate_to_specialist,
        get_common_solutions
    ],

    # Structured I/O types
    deps_type=CustomerSupportQuery,
    result_type=CustomerSupportResponse,

    # Optimization settings
    optimization_metric=customer_support_metric,
    auto_mode="medium",
)


# Usage example:
#
# from agent_foundry.agent_runner import run_agent
# from examples.agents.customer_support import customer_support_agent, CustomerSupportQuery
#
# # Run with string query
# result = await run_agent(
#     customer_support_agent,
#     "I've been trying to reset my password for 3 days and nothing works!"
# )
#
# # Or use structured input for better context
# query = CustomerSupportQuery(
#     customer_message="I've been trying to reset my password for 3 days and nothing works!",
#     customer_sentiment="frustrated",
#     ticket_priority="high"
# )
# result = await run_agent(customer_support_agent, query.customer_message, context=query)
#
# # Access structured output
# print("Response:", result.data.response)
# print("Type:", result.data.response_type)
# print("Follow-up needed:", result.data.follow_up_needed)
# print("Actions:", result.data.suggested_actions)
