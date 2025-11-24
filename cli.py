"""
Command-line interface for agent operations.

Provides three main commands:
- run: Execute an agent with a query
- eval: Evaluate agent performance
- optimize: Optimize agent prompts
"""
import asyncio
import sys
from typing import Optional

# Ensure .env is loaded (import agent_foundry to trigger .env loading)
import agent_foundry

from agent_foundry.agent_discovery import discover_agents
from agent_foundry.agent_runner import run_agent, run_eval, run_optimize


async def cmd_run(query: str, agent_name: str = "basic_agent"):
    """Run an agent with the given query."""
    try:
        agents = discover_agents()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\nMake sure to set required environment variables in your .env file:")
        print("  AGENT_MODULES=examples.agents")
        print("  AGENT_DATASETS_DIR=/path/to/datasets")
        print("  AGENT_PROMPTS_DIR=/path/to/prompts")
        return 1
    
    if agent_name not in agents:
        print(f"❌ Error: Agent '{agent_name}' not found.")
        print(f"\nAvailable agents: {', '.join(agents.keys())}")
        return 1
    
    agent = agents[agent_name]
    result = await run_agent(agent, query, use_active_config=True)
    print(f"\n{result.output}\n")
    return 0


async def cmd_eval(agent_name: str = "basic_agent"):
    """Evaluate an agent's performance."""
    try:
        agents = discover_agents()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\nMake sure to set required environment variables in your .env file:")
        print("  AGENT_MODULES=examples.agents")
        print("  AGENT_DATASETS_DIR=/path/to/datasets")
        print("  AGENT_PROMPTS_DIR=/path/to/prompts")
        return 1
    
    if agent_name not in agents:
        print(f"❌ Error: Agent '{agent_name}' not found.")
        print(f"\nAvailable agents: {', '.join(agents.keys())}")
        return 1
    
    agent = agents[agent_name]
    metrics = await run_eval(agent, verbose=True)
    return 0


async def cmd_optimize(agent_name: str = "basic_agent", mode: str = "medium", iterations: Optional[int] = None):
    """Optimize an agent's prompts."""
    try:
        agents = discover_agents()
    except ValueError as e:
        print(f"❌ Error: {e}")
        print("\nMake sure to set required environment variables in your .env file:")
        print("  AGENT_MODULES=examples.agents")
        print("  AGENT_DATASETS_DIR=/path/to/datasets")
        print("  AGENT_PROMPTS_DIR=/path/to/prompts")
        return 1
    
    if agent_name not in agents:
        print(f"❌ Error: Agent '{agent_name}' not found.")
        print(f"\nAvailable agents: {', '.join(agents.keys())}")
        return 1
    
    agent = agents[agent_name]
    
    # Set optimization mode
    if iterations:
        agent.max_full_evals = iterations
    else:
        agent.auto_mode = mode
        agent.max_full_evals = None
    
    results = await run_optimize(agent, verbose=True)
    
    if results.get(agent_name, {}).get("success"):
        return 0
    else:
        return 1


def print_help():
    """Print help message."""
    print("""
AgentFoundry CLI

Usage:
    python cli.py run <query> [agent_name]
        Run an agent with the given query
        
    python cli.py eval [agent_name]
        Evaluate an agent's performance on test examples
        
    python cli.py optimize [agent_name] [--mode light|medium|heavy] [--iterations N]
        Optimize an agent's prompts using DSPY GEPA
        
Examples:
    python cli.py run "What is machine learning?"
    python cli.py eval
    python cli.py eval basic_agent
    python cli.py optimize --mode light
    python cli.py optimize --iterations 5

Notes:
    - Agents are discovered from AGENT_MODULES environment variable
    - Default agent is 'basic_agent' if not specified
    - Environment variables are loaded from .env file in the project root
    """)


async def main():
    """Main CLI entry point."""
    if len(sys.argv) < 2:
        print_help()
        return 1
    
    command = sys.argv[1].lower()
    
    if command == "run":
        if len(sys.argv) < 3:
            print("Error: Query required for 'run' command")
            print("Usage: python cli.py run <query> [agent_name]")
            return 1
        query = sys.argv[2]
        agent_name = sys.argv[3] if len(sys.argv) > 3 else "basic_agent"
        return await cmd_run(query, agent_name)
    
    elif command == "eval":
        agent_name = sys.argv[2] if len(sys.argv) > 2 else "basic_agent"
        return await cmd_eval(agent_name)
    
    elif command == "optimize":
        agent_name = "basic_agent"
        mode = "medium"
        iterations = None
        
        # Parse arguments
        i = 2
        while i < len(sys.argv):
            if sys.argv[i] == "--mode" and i + 1 < len(sys.argv):
                mode = sys.argv[i + 1]
                i += 2
            elif sys.argv[i] == "--iterations" and i + 1 < len(sys.argv):
                iterations = int(sys.argv[i + 1])
                i += 2
            else:
                agent_name = sys.argv[i]
                i += 1
        
        return await cmd_optimize(agent_name, mode, iterations)
    
    elif command in ["help", "--help", "-h"]:
        print_help()
        return 0
    
    else:
        print(f"Error: Unknown command '{command}'")
        print_help()
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)

