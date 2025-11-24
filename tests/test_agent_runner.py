"""
Tests for agent runner functions.
"""
import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from pydantic import BaseModel, Field
from agent_foundry import ChatAgent, TaskAgent
from agent_foundry.agent_runner import run_agent, run_eval, run_optimize


@pytest.mark.asyncio
async def test_run_agent_basic():
    """Test basic agent running."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="You are a test assistant"
    )
    
    # Mock the Agent class
    with patch('agent_foundry.agent_runner.Agent') as MockAgent:
        mock_result = Mock()
        mock_result.output = "Test response"
        
        mock_agent_instance = AsyncMock()
        mock_agent_instance.run.return_value = mock_result
        
        # Mock both direct instantiation and subscript operation
        MockAgent.return_value = mock_agent_instance
        mock_agent_class = Mock()
        mock_agent_class.return_value = mock_agent_instance
        MockAgent.__getitem__.return_value = mock_agent_class
        
        result = await run_agent(metadata, "Test query")
        
        # Verify Agent was created with correct kwargs
        # Note: For plain Agent, MockAgent is called directly
        MockAgent.assert_called_once()
        call_kwargs = MockAgent.call_args[1]
        assert call_kwargs["model"] == "openai:gpt-4o"
        assert call_kwargs["system_prompt"] == "You are a test assistant"
        
        # Verify run was called
        mock_agent_instance.run.assert_called_once()
        assert result.output == "Test response"


@pytest.mark.asyncio
async def test_run_eval_basic():
    """Test basic evaluation."""
    test_examples = [
        {"query": "What is AI?", "keywords": ["artificial", "intelligence"]},
        {"query": "What is ML?", "keywords": ["machine", "learning"]}
    ]
    
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="Test",
        test_examples=test_examples
    )
    
    # Mock the Agent class
    with patch('agent_foundry.agent_runner.Agent') as MockAgent:
        mock_result = Mock()
        mock_result.output = "AI is artificial intelligence"
        
        mock_agent_instance = AsyncMock()
        mock_agent_instance.run.return_value = mock_result
        
        # Mock both direct instantiation and subscript operation
        MockAgent.return_value = mock_agent_instance
        mock_agent_class = Mock()
        mock_agent_class.return_value = mock_agent_instance
        MockAgent.__getitem__.return_value = mock_agent_class
        
        metrics = await run_eval(metadata, verbose=False)
        
        # Verify metrics structure
        assert 'average_score' in metrics
        assert 'min_score' in metrics
        assert 'max_score' in metrics
        assert 'num_tests' in metrics
        assert 'results' in metrics
        
        assert metrics['num_tests'] == 2
        assert len(metrics['results']) == 2
        assert 0.0 <= metrics['average_score'] <= 1.0


@pytest.mark.asyncio
async def test_run_eval_no_examples():
    """Test evaluation with no test examples raises error."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="Test",
        test_examples=[]
    )
    
    with pytest.raises(ValueError, match="No test examples"):
        await run_eval(metadata)


@pytest.mark.asyncio
async def test_run_optimize_single_agent():
    """Test optimization of a single agent."""
    import json
    from unittest.mock import mock_open
    
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="Test",
        training_examples=[{"query": "test1"}],
        validation_examples=[{"query": "test2"}],
        max_full_evals=2  # Quick test
    )
    
    # Mock the optimization function
    with patch('agent_foundry.agent_runner._dspy_optimize_agent') as mock_optimize:
        mock_optimize.return_value = "Optimized prompt"
        
        # Mock file operations for the config file
        mock_configs = [
            {
                "system_prompt": "Optimized prompt",
                "model": "openai:gpt-4o",
                "enabled": True,
                "metric": 0.85
            }
        ]
        
        with patch('builtins.open', mock_open(read_data=json.dumps(mock_configs))):
            with patch('agent_foundry.agent_runner.Path.exists', return_value=True):
                with patch('agent_foundry.agent_runner.json.load', return_value=mock_configs):
                    with patch('agent_foundry.agent_runner.json.dump'):
                        results = await run_optimize(metadata, verbose=False)
                        
                        # Verify optimization was called (once per model)
                        assert mock_optimize.call_count == 1
                        
                        # Verify results structure
                        assert "test_agent" in results
                        assert results["test_agent"]["success"] is True
                        assert results["test_agent"]["best_model"] == "openai:gpt-4o"
                        assert results["test_agent"]["best_score"] == 0.85


@pytest.mark.asyncio
async def test_run_optimize_multiple_agents():
    """Test optimization of multiple agents."""
    metadata1 = ChatAgent(
        agent_name="agent1",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="Test1",
        training_examples=[{"query": "test"}],
        validation_examples=[{"query": "val"}]
    )

    metadata2 = ChatAgent(
        agent_name="agent2",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="Test2",
        training_examples=[{"query": "test"}],
        validation_examples=[{"query": "val"}]
    )
    
    with patch('agent_foundry.agent_runner._dspy_optimize_agent') as mock_optimize:
        mock_optimize.return_value = "Optimized"
        
        results = await run_optimize([metadata1, metadata2], verbose=False)
        
        # Verify both were optimized
        assert len(results) == 2
        assert "agent1" in results
        assert "agent2" in results
        assert mock_optimize.call_count == 2


@pytest.mark.asyncio
async def test_run_optimize_missing_training_data():
    """Test optimization fails gracefully without training data."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o"],
        system_prompt="Test",
        training_examples=[],  # No training data
        validation_examples=[{"query": "val"}]
    )
    
    results = await run_optimize(metadata, verbose=False)
    
    assert "test_agent" in results
    assert "error" in results["test_agent"]
    assert "No training examples" in results["test_agent"]["error"]


def test_metrics_calculation():
    """Test that metrics are correctly calculated."""
    # This is more of an integration test, but ensures the metric function works
    from agent_foundry.metrics import composite_metric
    
    score = composite_metric(
        response="Machine learning is a method where computers learn from data.",
        query="What is machine learning?",
        keywords=["learn", "data"]
    )
    
    assert 0.0 <= score <= 1.0
    assert score > 0.5  # Should be a reasonable score for this response


@pytest.mark.asyncio
async def test_task_agent_with_structured_input():
    """Test that TaskAgent properly handles structured context input."""
    class TaskInput(BaseModel):
        user_id: str
        query_type: str
    
    class TaskOutput(BaseModel):
        result: str
        confidence: float
    
    agent = TaskAgent(
        agent_name="test_task_agent",
        models=["openai:gpt-4o"],
        result_type=TaskOutput,
        deps_type=TaskInput
    )
    
    # Mock the Agent class
    with patch('agent_foundry.agent_runner.Agent') as MockAgent:
        mock_result = Mock()
        mock_result.data = TaskOutput(result="Success", confidence=0.95)
        
        mock_agent_instance = AsyncMock()
        mock_agent_instance.run.return_value = mock_result
        
        # Mock the subscript operation for Agent[deps_type, result_type]
        mock_agent_class = Mock()
        mock_agent_class.return_value = mock_agent_instance
        MockAgent.__getitem__.return_value = mock_agent_class
        
        # Test with structured context
        context = TaskInput(user_id="123", query_type="analysis")
        result = await run_agent(agent, "Analyze this", context=context)
        
        # Verify the agent was called correctly
        mock_agent_instance.run.assert_called_once()
        assert result.data.result == "Success"
        assert result.data.confidence == 0.95


@pytest.mark.asyncio
async def test_chat_agent_with_message_history():
    """Test that ChatAgent properly handles message history."""
    agent = ChatAgent(
        agent_name="test_chat_agent",
        models=["openai:gpt-4o"]
    )
    
    # Mock the Agent class
    with patch('agent_foundry.agent_runner.Agent') as MockAgent:
        mock_result1 = Mock()
        mock_result1.data = "First response"
        mock_result1.all_messages.return_value = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First response"}
        ]
        
        mock_result2 = Mock()
        mock_result2.data = "Second response with context"
        
        mock_agent_instance = AsyncMock()
        mock_agent_instance.run.side_effect = [mock_result1, mock_result2]
        
        # Mock both direct instantiation and subscript operation
        MockAgent.return_value = mock_agent_instance
        mock_agent_class = Mock()
        mock_agent_class.return_value = mock_agent_instance
        MockAgent.__getitem__.return_value = mock_agent_class
        
        # First turn without history
        result1 = await run_agent(agent, "Hello")
        assert result1.data == "First response"
        
        # Second turn with history
        history = result1.all_messages()
        result2 = await run_agent(agent, "Continue", message_history=history)
        
        # Verify history was passed
        assert mock_agent_instance.run.call_count == 2
        second_call_kwargs = mock_agent_instance.run.call_args_list[1][1]
        assert "message_history" in second_call_kwargs
        assert second_call_kwargs["message_history"] == history


@pytest.mark.asyncio
async def test_task_agent_rejects_message_history():
    """Test that TaskAgent raises error when given message_history."""
    class TaskOutput(BaseModel):
        result: str
    
    agent = TaskAgent(
        agent_name="test_task_agent",
        models=["openai:gpt-4o"],
        result_type=TaskOutput
    )
    
    # Should raise ValueError when TaskAgent receives message_history
    with pytest.raises(ValueError, match="TaskAgent .* does not accept message_history"):
        await run_agent(agent, "Test query", message_history=[{"role": "user", "content": "Hi"}])


@pytest.mark.asyncio
async def test_chat_agent_rejects_context():
    """Test that ChatAgent raises error when given context."""
    agent = ChatAgent(
        agent_name="test_chat_agent",
        models=["openai:gpt-4o"]
    )
    
    # Should raise ValueError when ChatAgent receives context
    with pytest.raises(ValueError, match="ChatAgent .* does not accept context"):
        await run_agent(agent, "Test query", context={"some": "data"})
