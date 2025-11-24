"""
Main entry point demonstrating the three core functions:
- run_agent: Execute an agent
- run_eval: Evaluate agent performance
- run_optimize: Optimize agent prompts
"""
import asyncio
import os

# Ensure .env is loaded (import agent_foundry to trigger .env loading)
import agent_foundry

from examples.agents.basic import basic_agent
from agent_foundry.agent_runner import run_agent, run_eval, run_optimize
from agent_foundry.telemetry import configure_telemetry

# Configure telemetry (defaults to environment variable or disabled)
# Set AGENT_TELEMETRY_PROVIDER=logfire to enable Logfire
# Set AGENT_TELEMETRY_PROVIDER=console for simple console logging
# Set AGENT_TELEMETRY_PROVIDER=disabled to disable telemetry (default)
telemetry_provider = os.getenv("AGENT_TELEMETRY_PROVIDER", "disabled")
telemetry = configure_telemetry(provider=telemetry_provider)
telemetry.instrument_pydantic_ai()


async def demo_run_agent():
    """Demonstrate running an agent."""
    print("\n" + "="*60)
    print("DEMO: Running Agent")
    print("="*60 + "\n")
    
    query = "How does pyodide let you run Python in the browser? (short answer please)"
    result = await run_agent(basic_agent, query)
    
    print(f"Query: {query}")
    print(f"Response: {result.output}")
    print()


async def demo_run_eval():
    """Demonstrate evaluating an agent."""
    print("\n" + "="*60)
    print("DEMO: Evaluating Agent")
    print("="*60 + "\n")
    
    metrics = await run_eval(basic_agent, verbose=True)
    
    print(f"\nSummary:")
    print(f"  Average Score: {metrics['average_score']:.3f}")
    print(f"  Score Range: {metrics['min_score']:.3f} - {metrics['max_score']:.3f}")
    print()


async def demo_run_optimize():
    """Demonstrate optimizing an agent (commented out - expensive operation)."""
    print("\n" + "="*60)
    print("DEMO: Optimizing Agent (Commented Out)")
    print("="*60 + "\n")
    
    print("To run optimization, uncomment the code below:")
    print()
    print("# Use light mode for quick testing")
    print("basic_agent.max_full_evals = 5")
    print("results = await run_optimize(basic_agent)")
    print("print(f\"Success: {results['basic_agent']['success']}\")")
    print("print(f\"Score: {results['basic_agent']['metric_score']:.4f}\")")
    print()
    
    # Uncomment to run optimization:
    # basic_agent.max_full_evals = 5  # Quick test
    # results = await run_optimize(basic_agent)
    # print(f"\nOptimization Results:")
    # print(f"  Success: {results['basic_agent']['success']}")
    # if results['basic_agent'].get('metric_score'):
    #     print(f"  Metric Score: {results['basic_agent']['metric_score']:.4f}")


async def main():
    """Run all demos."""
    print("\n" + "="*60)
    print("AGENTFOUNDRY - Demo")
    print("="*60)
    
    # Demo 1: Run agent
    await demo_run_agent()
    
    # Demo 2: Evaluate agent
    await demo_run_eval()
    
    # Demo 3: Show optimization (commented out to avoid cost)
    await demo_run_optimize()
    
    print("="*60)
    print("Demo Complete!")
    print("="*60 + "\n")


if __name__ == '__main__':
    asyncio.run(main())
