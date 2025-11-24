"""
Example script demonstrating how to run optimization programmatically.

This shows how to optimize agents with custom settings without using the Makefile.
"""
import asyncio
from pathlib import Path

from agent_foundry.optimize_agents import optimize_all_agents


async def main():
    """Example optimization with custom parameters."""
    
    print("=" * 70)
    print("Example: Optimizing Agents with Custom Settings")
    print("=" * 70)
    print()
    
    # Example 1: Optimize all agents with default model (light mode)
    print("Example 1: Optimize all agents with light mode (faster)")
    print("-" * 70)
    results = await optimize_all_agents(
        models=["openai:gpt-4o"],
        auto_mode="light"  # Quick experimentation mode
    )
    print()
    
    # Example 2: Optimize specific agent with medium mode
    # Uncomment to run:
    # print("Example 2: Optimize specific agent with medium mode")
    # print("-" * 70)
    # results = await optimize_all_agents(
    #     agent_names=["basic_agent"],
    #     models=["openai:gpt-4o"],
    #     auto_mode="medium"  # Balanced optimization
    # )
    # print()
    
    print("=" * 70)
    print("Optimization Examples Complete!")
    print("=" * 70)
    print()
    print("Next steps:")
    print("1. Review the optimized prompts in optimize/prompts/")
    print("2. Enable the optimized prompt by setting 'enabled': true")
    print("3. Test the agent with: make run")
    print()


if __name__ == "__main__":
    asyncio.run(main())

