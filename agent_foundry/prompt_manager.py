"""
Utility functions for managing and comparing agent prompt configurations.
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional


def list_agent_configs(prompts_dir: Optional[Path] = None) -> Dict[str, List[Dict[str, Any]]]:
    """
    List all agent configurations.
    
    Returns:
        Dictionary mapping agent names to their configurations
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    configs = {}
    for json_file in prompts_dir.glob("*.json"):
        agent_name = json_file.stem
        with open(json_file, 'r') as f:
            configs[agent_name] = json.load(f)
    
    return configs


def get_enabled_config(agent_name: str, prompts_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """
    Get the currently enabled configuration for an agent.
    
    Args:
        agent_name: Name of the agent
        prompts_dir: Directory containing prompt configurations
        
    Returns:
        The enabled configuration or None if not found
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    config_file = prompts_dir / f"{agent_name}.json"
    if not config_file.exists():
        return None
    
    with open(config_file, 'r') as f:
        configs = json.load(f)
    
    for config in configs:
        if config.get('enabled', False):
            return config
    
    return None


def enable_config(agent_name: str, config_index: int, prompts_dir: Optional[Path] = None) -> bool:
    """
    Enable a specific configuration by index and disable all others.
    
    Args:
        agent_name: Name of the agent
        config_index: Index of the configuration to enable (0-based)
        prompts_dir: Directory containing prompt configurations
        
    Returns:
        True if successful, False otherwise
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    config_file = prompts_dir / f"{agent_name}.json"
    if not config_file.exists():
        print(f"Configuration file not found: {config_file}")
        return False
    
    with open(config_file, 'r') as f:
        configs = json.load(f)
    
    if config_index < 0 or config_index >= len(configs):
        print(f"Configuration index {config_index} out of range for agent '{agent_name}' (0-{len(configs)-1})")
        return False
    
    # Enable the selected config, disable all others
    for idx, config in enumerate(configs):
        config['enabled'] = (idx == config_index)
    
    with open(config_file, 'w') as f:
        json.dump(configs, f, indent=2)
    
    enabled_config = configs[config_index]
    print(f"✓ Enabled configuration #{config_index} for agent '{agent_name}'")
    print(f"  Model: {enabled_config.get('model')}")
    metric = enabled_config.get('metric')
    if metric is not None:
        print(f"  Metric: {metric:.4f}")
    print(f"  Prompt: {enabled_config.get('system_prompt', '')[:60]}...")
    return True


def compare_configs(agent_name: str, config_index1: int, config_index2: int, prompts_dir: Optional[Path] = None):
    """
    Compare two configurations for an agent by index.
    
    Args:
        agent_name: Name of the agent
        config_index1: First configuration index (0-based)
        config_index2: Second configuration index (0-based)
        prompts_dir: Directory containing prompt configurations
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    config_file = prompts_dir / f"{agent_name}.json"
    if not config_file.exists():
        print(f"Configuration file not found: {config_file}")
        return
    
    with open(config_file, 'r') as f:
        configs = json.load(f)
    
    if config_index1 < 0 or config_index1 >= len(configs):
        print(f"Configuration index {config_index1} out of range")
        return
    if config_index2 < 0 or config_index2 >= len(configs):
        print(f"Configuration index {config_index2} out of range")
        return
    
    config1 = configs[config_index1]
    config2 = configs[config_index2]
    
    print(f"\n{'='*70}")
    print(f"Comparing configurations for agent: {agent_name}")
    print(f"{'='*70}\n")
    
    print(f"Configuration #{config_index1}")
    print(f"  Model: {config1.get('model')}")
    print(f"  Enabled: {config1.get('enabled')}")
    metric1 = config1.get('metric')
    if metric1 is not None:
        print(f"  Optimization Metric: {metric1:.4f}")
    print(f"  Prompt length: {len(config1.get('system_prompt', ''))} characters")
    print(f"  Prompt:\n{config1.get('system_prompt', '')}\n")
    
    print(f"{'='*70}\n")
    
    print(f"Configuration #{config_index2}")
    print(f"  Model: {config2.get('model')}")
    print(f"  Enabled: {config2.get('enabled')}")
    metric2 = config2.get('metric')
    if metric2 is not None:
        print(f"  Optimization Metric: {metric2:.4f}")
    print(f"  Prompt length: {len(config2.get('system_prompt', ''))} characters")
    print(f"  Prompt:\n{config2.get('system_prompt', '')}\n")
    
    print(f"{'='*70}\n")


def print_summary(prompts_dir: Optional[Path] = None):
    """
    Print a summary of all agent configurations.
    
    Args:
        prompts_dir: Directory containing prompt configurations
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    configs = list_agent_configs(prompts_dir)
    
    print(f"\n{'='*70}")
    print("Agent Configuration Summary")
    print(f"{'='*70}\n")
    
    for agent_name, agent_configs in configs.items():
        print(f"Agent: {agent_name}")
        print(f"  Total configurations: {len(agent_configs)}")
        
        for idx, config in enumerate(agent_configs):
            status = "✓ ENABLED" if config.get('enabled') else "  disabled"
            metric = config.get('metric')
            metric_str = f" [metric: {metric:.4f}]" if metric is not None else ""
            prompt_preview = config.get('system_prompt', '')[:40] + "..." if len(config.get('system_prompt', '')) > 40 else config.get('system_prompt', '')
            print(f"  [{status}] #{idx}: {config.get('model')}{metric_str} - {prompt_preview}")
        
        print()
    
    print(f"{'='*70}\n")


def main():
    """Interactive prompt manager."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m optimize.prompt_manager summary")
        print("  python -m optimize.prompt_manager enable <agent_name> <config_index>")
        print("  python -m optimize.prompt_manager compare <agent_name> <index1> <index2>")
        return
    
    command = sys.argv[1]
    
    if command == "summary":
        print_summary()
    
    elif command == "enable" and len(sys.argv) == 4:
        agent_name = sys.argv[2]
        try:
            config_index = int(sys.argv[3])
            enable_config(agent_name, config_index)
        except ValueError:
            print(f"Error: config_index must be an integer, got '{sys.argv[3]}'")
    
    elif command == "compare" and len(sys.argv) == 5:
        agent_name = sys.argv[2]
        try:
            index1 = int(sys.argv[3])
            index2 = int(sys.argv[4])
            compare_configs(agent_name, index1, index2)
        except ValueError:
            print(f"Error: indices must be integers")
    
    else:
        print("Invalid command or arguments")
        print("Usage:")
        print("  python -m optimize.prompt_manager summary")
        print("  python -m optimize.prompt_manager enable <agent_name> <config_index>")
        print("  python -m optimize.prompt_manager compare <agent_name> <index1> <index2>")


if __name__ == "__main__":
    main()

