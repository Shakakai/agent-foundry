"""
Tests for AgentMetadata, TaskAgent, and ChatAgent classes.
"""
import pytest
from pathlib import Path
from pydantic import BaseModel, Field
from agent_foundry import TaskAgent, ChatAgent, AgentMetadata


def test_agent_metadata_creation():
    """Test basic TaskAgent creation."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )

    assert agent.agent_name == "test_agent"
    assert agent.models == ["openai:gpt-4o"]
    assert agent.temperature == 0.7  # default
    assert agent.max_tokens == 2000  # default
    assert agent.agent_type == "task"
    assert agent.is_task_agent() is True


def test_agent_metadata_requires_models():
    """Test that agents require at least one model."""
    with pytest.raises(ValueError, match="must have at least one model"):
        agent = ChatAgent(
            agent_name="test_agent",
            models=[],  # Empty list should raise error
        )


def test_agent_metadata_with_multiple_models():
    """Test TaskAgent with multiple models."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        result_type=TestResult
    )

    assert len(agent.models) == 2
    assert "openai:gpt-4o" in agent.models
    assert "openai:gpt-4o-mini" in agent.models


def test_agent_metadata_with_examples():
    """Test TaskAgent with training/validation examples."""
    class TestResult(BaseModel):
        answer: str

    training = [{"query": "test1", "keywords": ["test"]}]
    validation = [{"query": "test2", "keywords": ["test"]}]

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult,
        training_examples=training,
        validation_examples=validation
    )

    assert len(agent.training_examples) == 1
    assert len(agent.validation_examples) == 1
    assert agent.training_examples[0]["query"] == "test1"


def test_to_pydantic_ai_kwargs_with_config():
    """Test conversion to pydantic-ai kwargs with provided config."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult,
        retries=3
    )

    config = {
        "model": "openai:gpt-4o",
        "system_prompt": "Test prompt"
    }

    kwargs = agent.to_pydantic_ai_kwargs(config)

    assert kwargs["model"] == "openai:gpt-4o"
    assert kwargs["system_prompt"] == "Test prompt"
    assert kwargs["retries"] == 3


def test_to_dspy_config():
    """Test conversion to DSPY configuration."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        result_type=TestResult,
        training_examples=[{"query": "test"}],
        auto_mode="light"
    )

    config = agent.to_dspy_config("openai:gpt-4o")

    assert config["agent_name"] == "test_agent"
    assert config["model"] == "openai:gpt-4o"
    assert config["dspy_model"] == "gpt-4o"  # Provider prefix removed
    assert config["auto_mode"] == "light"
    assert len(config["training_data"]) == 1


def test_config_file_property():
    """Test config_file property."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )

    config_file = agent.config_file
    assert isinstance(config_file, Path)
    assert config_file.name == "test_agent.json"


def test_repr():
    """Test string representation."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        result_type=TestResult,
        training_examples=[{"query": "test"}],
        validation_examples=[{"query": "val"}],
        test_examples=[{"query": "test1"}, {"query": "test2"}]
    )

    repr_str = repr(agent)
    assert "test_agent" in repr_str
    assert "models=" in repr_str
    assert "train=1" in repr_str
    assert "val=1" in repr_str
    assert "test=2" in repr_str


def test_model_format_conversion():
    """Test that model format is correctly converted for DSPY."""
    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test",
        models=["anthropic:claude-3-5-sonnet"],
        result_type=TestResult
    )

    config = agent.to_dspy_config("anthropic:claude-3-5-sonnet")
    assert config["dspy_model"] == "claude-3-5-sonnet"

    # Test model without provider prefix
    agent2 = TaskAgent(
        agent_name="test2",
        models=["gpt-4o"],
        result_type=TestResult
    )

    config2 = agent2.to_dspy_config("gpt-4o")
    assert config2["dspy_model"] == "gpt-4o"


def test_get_active_model_and_prompt():
    """Test getting active model and system prompt."""
    import json
    from unittest.mock import mock_open, patch

    class TestResult(BaseModel):
        answer: str

    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )

    mock_config = [
        {
            "model": "openai:gpt-4o",
            "system_prompt": "Test prompt",
            "enabled": True,
            "metric": 0.85
        }
    ]

    with patch('builtins.open', mock_open(read_data=json.dumps(mock_config))):
        with patch.object(Path, 'exists', return_value=True):
            active_model = agent.get_active_model()
            active_prompt = agent.get_active_system_prompt()

            assert active_model == "openai:gpt-4o"
            assert active_prompt == "Test prompt"


def test_task_agent_requires_result_type():
    """Test that task agents must have result_type defined."""
    class TestResult(BaseModel):
        answer: str = Field(description="The answer")

    # TaskAgent without result_type should raise error
    with pytest.raises(ValueError, match="TaskAgent .* must have result_type"):
        agent = TaskAgent(
            agent_name="test_task_agent",
            models=["openai:gpt-4o"],
            result_type=None  # Task agents require result_type
        )

    # TaskAgent with result_type should work
    agent = TaskAgent(
        agent_name="test_task_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )
    assert agent.result_type == TestResult
    assert agent.agent_type == "task"
    assert agent.is_task_agent() is True


def test_chat_agent_optional_result_type():
    """Test that chat agents can have optional result_type."""
    class ChatResult(BaseModel):
        response: str = Field(description="Chat response")

    # ChatAgent without result_type should work
    agent = ChatAgent(
        agent_name="test_chat_agent",
        models=["openai:gpt-4o"],
        result_type=None
    )
    assert agent.result_type is None
    assert agent.agent_type == "chat"
    assert agent.is_chat_agent() is True

    # ChatAgent with result_type should also work
    agent = ChatAgent(
        agent_name="test_chat_agent_structured",
        models=["openai:gpt-4o"],
        result_type=ChatResult
    )
    assert agent.result_type == ChatResult
    assert agent.agent_type == "chat"
    assert agent.is_chat_agent() is True


def test_agent_type_helpers():
    """Test is_task_agent and is_chat_agent helper methods."""
    class TestResult(BaseModel):
        answer: str

    task_agent = TaskAgent(
        agent_name="task_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )

    chat_agent = ChatAgent(
        agent_name="chat_agent",
        models=["openai:gpt-4o"]
    )

    assert task_agent.is_task_agent() is True
    assert task_agent.is_chat_agent() is False

    assert chat_agent.is_task_agent() is False
    assert chat_agent.is_chat_agent() is True


def test_task_agent_type_is_task():
    """Test that TaskAgent has agent_type='task'."""
    class TestResult(BaseModel):
        answer: str

    # TaskAgent should have agent_type set to 'task'
    agent = TaskAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )
    assert agent.agent_type == "task"
    assert agent.is_task_agent() is True
    assert agent.is_chat_agent() is False


def test_chat_agent_type_is_chat():
    """Test that ChatAgent has agent_type='chat'."""
    # ChatAgent should have agent_type set to 'chat'
    agent = ChatAgent(
        agent_name="test_agent",
        models=["openai:gpt-4o"]
    )
    assert agent.agent_type == "chat"
    assert agent.is_chat_agent() is True
    assert agent.is_task_agent() is False


def test_repr_includes_agent_type():
    """Test that __repr__ includes agent_type."""
    class TestResult(BaseModel):
        answer: str

    task_agent = TaskAgent(
        agent_name="test_task",
        models=["openai:gpt-4o"],
        result_type=TestResult
    )

    chat_agent = ChatAgent(
        agent_name="test_chat",
        models=["openai:gpt-4o"]
    )

    assert "TaskAgent" in repr(task_agent) or "type='task'" in repr(task_agent)
    assert "ChatAgent" in repr(chat_agent) or "type='chat'" in repr(chat_agent)
