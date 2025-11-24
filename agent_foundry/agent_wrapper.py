import json
from pathlib import Path
from typing import Optional
from pydantic_ai import Agent


def ConfiguredAgent(agent_name: str, prompts_dir: Optional[Path] = None) -> Agent:
    """
    Create and return a pydantic_ai Agent configured from a JSON file.
    
    Args:
        agent_name: Unique name for the agent (used to find the JSON file)
        prompts_dir: Optional directory path for prompts. Defaults to optimize/prompts
        
    Returns:
        A configured pydantic_ai.Agent instance
        
    Raises:
        FileNotFoundError: If the configuration file doesn't exist
        ValueError: If the configuration is invalid or no enabled config is found
    """
    if prompts_dir is None:
        # Default to optimize/prompts relative to this file
        prompts_dir = Path(__file__).parent / "prompts"
    else:
        prompts_dir = Path(prompts_dir)
    
    config = _load_config(agent_name, prompts_dir)
    agent = _create_agent(agent_name, config)
    
    return agent


def _load_config(agent_name: str, prompts_dir: Path) -> dict:
    """Load and return the enabled configuration for this agent."""
    config_file = prompts_dir / f"{agent_name}.json"
    
    if not config_file.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_file}"
        )
    
    with open(config_file, 'r') as f:
        configs = json.load(f)
    
    if not isinstance(configs, list):
        raise ValueError(
            f"Configuration file must contain an array: {config_file}"
        )
    
    # Find the enabled configuration
    enabled_configs = [cfg for cfg in configs if cfg.get('enabled', False)]
    
    if len(enabled_configs) == 0:
        raise ValueError(
            f"No enabled configuration found in {config_file}"
        )
    
    if len(enabled_configs) > 1:
        raise ValueError(
            f"Multiple enabled configurations found in {config_file}. "
            f"Only one configuration can have 'enabled' set to True."
        )
    
    return enabled_configs[0]


def _create_agent(agent_name: str, config: dict) -> Agent:
    """Create and return a pydantic_ai Agent with the loaded configuration."""
    model = config.get('model')
    system_prompt = config.get('system_prompt', '')
    
    if not model:
        raise ValueError(
            f"Configuration for agent '{agent_name}' must include 'model'"
        )
    
    # Create the agent with model and system prompt
    agent = Agent(model, system_prompt=system_prompt if system_prompt else None)
    
    return agent

