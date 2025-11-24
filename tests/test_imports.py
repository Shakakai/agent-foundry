"""
Test that clean imports work correctly.
"""
import pytest


def test_agent_foundry_imports():
    """Test that agent_foundry module exports work."""
    from agent_foundry import (
        TaskAgent, ChatAgent, AgentMetadata,
        run_agent, run_eval, run_optimize,
        ChatMessage, ConversationHistory
    )

    # Primary API
    assert TaskAgent is not None
    assert ChatAgent is not None
    
    # Base class (advanced use)
    assert AgentMetadata is not None
    
    # Core functions
    assert run_agent is not None
    assert run_eval is not None
    assert run_optimize is not None
    
    # Types
    assert ChatMessage is not None
    assert ConversationHistory is not None


def test_examples_agents_imports():
    """Test that examples.agents module exports work."""
    from examples.agents import basic_agent

    assert basic_agent is not None
    assert basic_agent.agent_name == "basic_agent"


def test_full_workflow_imports():
    """Test that a complete workflow can import cleanly."""
    # This demonstrates the clean API
    from examples.agents import basic_agent
    from agent_foundry import run_agent, run_eval, run_optimize

    # Verify all components are available
    assert basic_agent is not None
    assert callable(run_agent)
    assert callable(run_eval)
    assert callable(run_optimize)

    # Verify metadata has expected attributes
    assert hasattr(basic_agent, 'agent_name')
    assert hasattr(basic_agent, 'default_model')  # Updated from 'model'
    assert hasattr(basic_agent, 'system_prompt')
    assert hasattr(basic_agent, 'training_examples')
    assert hasattr(basic_agent, 'validation_examples')
    assert hasattr(basic_agent, 'test_examples')
