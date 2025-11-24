"""
AgentFoundry - A professional framework for building and optimizing AI agents.

AgentFoundry provides a unified, type-safe architecture for creating AI agents
that can be iteratively improved through genetic algorithm-based prompt optimization
using Pydantic AI and DSPy.

Main Components:
- TaskAgent: Agent for specific tasks with structured outputs (recommended)
- ChatAgent: Agent for conversational interactions (recommended)
- AgentMetadata: Base class for agent configuration (use TaskAgent/ChatAgent instead)
- run_agent: Execute an agent with a query
- run_eval: Evaluate agent performance on test examples
- run_optimize: Optimize agent prompts using DSPy GEPA
- discover_agents: Automatically discover agents from modules

Example:
    >>> from agent_foundry import TaskAgent, run_agent
    >>> from pydantic import BaseModel, Field
    >>> 
    >>> class MathResult(BaseModel):
    ...     answer: float = Field(description="The calculated result")
    >>> 
    >>> agent = TaskAgent(
    ...     agent_name="math_solver",
    ...     result_type=MathResult,
    ...     models=["openai:gpt-4o"]
    ... )
    >>> result = await run_agent(agent, "What is 25 * 4?")
"""

# Load .env file if it exists (before any other imports that might need env vars)
from pathlib import Path
try:
    from dotenv import load_dotenv
    # Load .env from project root
    project_root = Path(__file__).parent.parent
    env_file = project_root / ".env"
    if env_file.exists():
        load_dotenv(env_file)
except ImportError:
    # python-dotenv not installed, skip loading
    pass

from agent_foundry.__version__ import __version__

# Lazy imports to avoid circular import issues when running as a module
def __getattr__(name):
    """Lazy import mechanism for main API components."""
    if name == "TaskAgent":
        from agent_foundry.agent_metadata import TaskAgent
        return TaskAgent
    elif name == "ChatAgent":
        from agent_foundry.agent_metadata import ChatAgent
        return ChatAgent
    elif name == "AgentMetadata":
        from agent_foundry.agent_metadata import AgentMetadata
        return AgentMetadata
    elif name == "run_agent":
        from agent_foundry.agent_runner import run_agent
        return run_agent
    elif name == "run_eval":
        from agent_foundry.agent_runner import run_eval
        return run_eval
    elif name == "run_optimize":
        from agent_foundry.agent_runner import run_optimize
        return run_optimize
    elif name == "discover_agents":
        from agent_foundry.agent_discovery import discover_agents
        return discover_agents
    elif name == "AgentModule":
        from agent_foundry.optimize_agents import AgentModule
        return AgentModule
    elif name == "configure_telemetry":
        from agent_foundry.telemetry import configure_telemetry
        return configure_telemetry
    elif name == "get_telemetry":
        from agent_foundry.telemetry import get_telemetry
        return get_telemetry
    elif name == "ChatMessage":
        from agent_foundry.types import ChatMessage
        return ChatMessage
    elif name == "ConversationHistory":
        from agent_foundry.types import ConversationHistory
        return ConversationHistory
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "__version__",
    # Recommended API (use these)
    "TaskAgent",
    "ChatAgent",
    # Base class (use TaskAgent/ChatAgent instead)
    "AgentMetadata",
    # Core functions
    "run_agent",
    "run_eval",
    "run_optimize",
    "discover_agents",
    # Types
    "ChatMessage",
    "ConversationHistory",
    # Advanced
    "AgentModule",
    "configure_telemetry",
    "get_telemetry",
]
