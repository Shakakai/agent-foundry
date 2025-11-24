"""
Discover and collect all agents in the project for optimization.

Agents are discovered by importing module(s) specified in the AGENT_MODULES
environment variable and finding all AgentMetadata instances.
"""
import importlib
import inspect
import os
from pathlib import Path
from typing import List, Dict
from agent_foundry.agent_metadata import AgentMetadata


def discover_agents() -> Dict[str, AgentMetadata]:
    """
    Discover all AgentMetadata instances from modules specified in AGENT_MODULES env var.
    
    Environment variable:
        AGENT_MODULES: Comma-separated list of Python module paths to import
                      Example: "examples.agents,myproject.agents"
    
    Returns:
        Dict mapping agent names to their AgentMetadata instances
    
    Raises:
        ValueError: If AGENT_MODULES environment variable is not set
    """
    agent_modules_env = os.environ.get('AGENT_MODULES')
    if not agent_modules_env:
        raise ValueError(
            "AGENT_MODULES environment variable is required. "
            "Set it to comma-separated module path(s) containing agents.\n"
            "Example: export AGENT_MODULES=examples.agents"
        )
    
    agents_dict = {}
    module_paths = [m.strip() for m in agent_modules_env.split(',')]
    
    for module_path in module_paths:
        if not module_path:
            continue
            
        try:
            module = importlib.import_module(module_path)
            
            # Find all AgentMetadata instances in the module
            for name, obj in inspect.getmembers(module):
                if isinstance(obj, AgentMetadata):
                    # Use the agent_name from AgentMetadata, not the variable name
                    agent_name = obj.agent_name
                    if agent_name in agents_dict:
                        print(f"Warning: Duplicate agent name '{agent_name}' found in {module_path}")
                    agents_dict[agent_name] = obj
                    
        except Exception as e:
            print(f"Warning: Could not import module '{module_path}': {e}")
            continue
    
    if not agents_dict:
        print(f"Warning: No AgentMetadata instances found in modules: {module_paths}")
    
    return agents_dict


def get_agent_config_files(prompts_dir: Path = None) -> List[str]:
    """
    Get all agent configuration files from the prompts directory.
    
    Returns:
        List of agent configuration file base names (without .json extension)
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    config_files = []
    for json_file in prompts_dir.glob("*.json"):
        config_files.append(json_file.stem)
    
    return config_files

