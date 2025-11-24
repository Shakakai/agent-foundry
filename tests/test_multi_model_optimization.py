"""
Tests for multi-model optimization functionality.
"""
import pytest
import json
from unittest.mock import Mock, patch, AsyncMock, mock_open
from agent_foundry import ChatAgent
from agent_foundry.agent_runner import run_optimize


@pytest.mark.asyncio
async def test_run_optimize_multiple_models():
    """Test optimization across multiple models."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        system_prompt="Test",
        training_examples=[{"query": "test1"}],
        validation_examples=[{"query": "test2"}],
        max_full_evals=2
    )
    
    # Mock the optimization function
    with patch('agent_foundry.agent_runner._dspy_optimize_agent') as mock_optimize:
        mock_optimize.return_value = "Optimized prompt"
        
        # Mock file operations
        mock_config_data = [
            {
                "system_prompt": "Test 1",
                "model": "openai:gpt-4o",
                "enabled": False,
                "metric": 0.85
            },
            {
                "system_prompt": "Test 2",
                "model": "openai:gpt-4o-mini",
                "enabled": False,
                "metric": 0.75
            }
        ]
        
        with patch('builtins.open', mock_open(read_data=json.dumps(mock_config_data))):
            with patch('agent_foundry.agent_runner.Path.exists', return_value=True):
                with patch('agent_foundry.agent_runner.json.load', return_value=mock_config_data):
                    with patch('agent_foundry.agent_runner.json.dump') as mock_dump:
                        results = await run_optimize(metadata, verbose=False)
                        
                        # Verify optimization was called for both models
                        assert mock_optimize.call_count == 2
                        
                        # Verify results structure
                        assert "test_agent" in results
                        assert results["test_agent"]["success"] is True
                        assert "model_results" in results["test_agent"]
                        assert len(results["test_agent"]["model_results"]) == 2
                        
                        # Verify best model selection
                        assert results["test_agent"]["best_model"] == "openai:gpt-4o"
                        assert results["test_agent"]["best_score"] == 0.85


@pytest.mark.asyncio
async def test_best_model_enabled():
    """Test that the best model is automatically enabled."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        system_prompt="Test",
        training_examples=[{"query": "test1"}],
        validation_examples=[{"query": "test2"}],
        max_full_evals=2
    )
    
    with patch('agent_foundry.agent_runner._dspy_optimize_agent') as mock_optimize:
        mock_optimize.return_value = "Optimized"
        
        # Mock configs where gpt-4o-mini has better score
        mock_configs = [
            {
                "system_prompt": "Test 1",
                "model": "openai:gpt-4o",
                "enabled": False,
                "metric": 0.70
            },
            {
                "system_prompt": "Test 2",
                "model": "openai:gpt-4o-mini",
                "enabled": False,
                "metric": 0.90  # Better score
            }
        ]
        
        saved_configs = []
        
        def capture_dump(data, f, **kwargs):
            saved_configs.append(data)
        
        with patch('builtins.open', mock_open(read_data=json.dumps(mock_configs))):
            with patch('agent_foundry.agent_runner.Path.exists', return_value=True):
                with patch('agent_foundry.agent_runner.json.load', return_value=mock_configs.copy()):
                    with patch('agent_foundry.agent_runner.json.dump', side_effect=capture_dump):
                        results = await run_optimize(metadata, verbose=False)
                        
                        # Verify gpt-4o-mini was selected as best
                        assert results["test_agent"]["best_model"] == "openai:gpt-4o-mini"
                        assert results["test_agent"]["best_score"] == 0.90
                        
                        # Verify configs were saved with correct enabled state
                        if saved_configs:
                            final_configs = saved_configs[-1]
                            gpt4o_enabled = any(c.get('model') == 'openai:gpt-4o' and c.get('enabled') for c in final_configs)
                            gpt4o_mini_enabled = any(c.get('model') == 'openai:gpt-4o-mini' and c.get('enabled') for c in final_configs)
                            
                            assert not gpt4o_enabled, "gpt-4o should not be enabled"
                            assert gpt4o_mini_enabled, "gpt-4o-mini should be enabled"


@pytest.mark.asyncio
async def test_only_one_model_enabled():
    """Test that exactly one model is enabled after optimization."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        system_prompt="Test",
        training_examples=[{"query": "test1"}],
        validation_examples=[{"query": "test2"}],
        max_full_evals=2
    )
    
    with patch('agent_foundry.agent_runner._dspy_optimize_agent') as mock_optimize:
        mock_optimize.return_value = "Optimized"
        
        mock_configs = [
            {"system_prompt": "1", "model": "openai:gpt-4o", "enabled": False, "metric": 0.70},
            {"system_prompt": "2", "model": "openai:gpt-4o-mini", "enabled": False, "metric": 0.85},
            {"system_prompt": "3", "model": "openai:gpt-3.5-turbo", "enabled": False, "metric": 0.80}
        ]
        
        saved_configs = []
        
        def capture_dump(data, f, **kwargs):
            saved_configs.append(data)
        
        with patch('builtins.open', mock_open(read_data=json.dumps(mock_configs))):
            with patch('agent_foundry.agent_runner.Path.exists', return_value=True):
                with patch('agent_foundry.agent_runner.json.load', return_value=mock_configs.copy()):
                    with patch('agent_foundry.agent_runner.json.dump', side_effect=capture_dump):
                        results = await run_optimize(metadata, verbose=False)
                        
                        # Verify gpt-4o-mini (highest score) is best
                        assert results["test_agent"]["best_model"] == "openai:gpt-4o-mini"
                        
                        # Verify exactly one config is enabled
                        if saved_configs:
                            final_configs = saved_configs[-1]
                            enabled_count = sum(1 for c in final_configs if c.get('enabled'))
                            assert enabled_count == 1, f"Expected exactly 1 enabled config, got {enabled_count}"
                            
                            # Verify it's the right one
                            enabled_model = next((c.get('model') for c in final_configs if c.get('enabled')), None)
                            assert enabled_model == "openai:gpt-4o-mini"


@pytest.mark.asyncio
async def test_optimization_with_failures():
    """Test that optimization continues even if some models fail."""
    metadata = ChatAgent(
        agent_name="test_agent",
        default_model="openai:gpt-4o",
        models=["openai:gpt-4o", "openai:gpt-4o-mini"],
        system_prompt="Test",
        training_examples=[{"query": "test1"}],
        validation_examples=[{"query": "test2"}],
        max_full_evals=2
    )
    
    # Mock optimization to fail for first model, succeed for second
    def mock_optimize_side_effect(agent_name, model, **kwargs):
        if model == "openai:gpt-4o":
            raise Exception("Optimization failed")
        return "Optimized prompt"
    
    with patch('agent_foundry.agent_runner._dspy_optimize_agent', side_effect=mock_optimize_side_effect):
        mock_configs = [
            {"system_prompt": "Test", "model": "openai:gpt-4o-mini", "enabled": False, "metric": 0.80}
        ]
        
        with patch('builtins.open', mock_open(read_data=json.dumps(mock_configs))):
            with patch('agent_foundry.agent_runner.Path.exists', return_value=True):
                with patch('agent_foundry.agent_runner.json.load', return_value=mock_configs):
                    with patch('agent_foundry.agent_runner.json.dump'):
                        results = await run_optimize(metadata, verbose=False)
                        
                        # Verify overall success (at least one model succeeded)
                        assert results["test_agent"]["success"] is True
                        
                        # Verify gpt-4o failed
                        assert results["test_agent"]["model_results"]["openai:gpt-4o"]["success"] is False
                        
                        # Verify gpt-4o-mini succeeded
                        assert results["test_agent"]["model_results"]["openai:gpt-4o-mini"]["success"] is True
                        
                        # Verify best model is the one that succeeded
                        assert results["test_agent"]["best_model"] == "openai:gpt-4o-mini"

