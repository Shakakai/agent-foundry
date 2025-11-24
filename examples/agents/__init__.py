"""
Example agents for demonstrating the AgentFoundry library.

These agents serve as examples of different use cases and demonstrate
the library's versatility across various domains.

Available example agents:
- basic_agent: Math problem solver with tool usage (Task Agent)
- basic_chat_agent: Conversational math tutor (Chat Agent)
- data_analyst_agent: Data analysis and insights generation
- code_reviewer_agent: Code review and quality assessment
- customer_support_agent: Customer service interactions

Import agents from this module:
    from examples.agents import basic_agent, basic_chat_agent, data_analyst_agent
"""
from examples.agents.basic import basic_agent
from examples.agents.basic_chat import basic_chat_agent
from examples.agents.data_analyst import data_analyst_agent
from examples.agents.code_reviewer import code_reviewer_agent
from examples.agents.customer_support import customer_support_agent

__all__ = [
    "basic_agent",
    "basic_chat_agent",
    "data_analyst_agent",
    "code_reviewer_agent",
    "customer_support_agent",
]
