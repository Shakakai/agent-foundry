"""
Evaluate an agent configuration against test examples.

This helps you compare different configurations (e.g., original vs optimized).
"""
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

from agent_foundry.agent_wrapper import ConfiguredAgent
from agent_foundry.dataset import get_test_examples
from agent_foundry.metrics import composite_metric


async def evaluate_agent_config(
    agent_name: str,
    test_examples: List[Dict[str, Any]],
    prompts_dir: Optional[Path] = None
) -> Dict[str, float]:
    """
    Evaluate an agent configuration against test examples.
    
    Args:
        agent_name: Name of the agent to evaluate
        test_examples: List of test examples
        prompts_dir: Directory containing prompt configurations
        
    Returns:
        Dictionary containing evaluation metrics
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    # Load the agent with its current enabled configuration
    try:
        agent = ConfiguredAgent(agent_name, prompts_dir)
    except Exception as e:
        print(f"Error loading agent '{agent_name}': {e}")
        return {"error": 1.0}
    
    scores = []
    results = []
    
    print(f"\nEvaluating agent: {agent_name}")
    print(f"Running {len(test_examples)} test examples...\n")
    
    for i, example in enumerate(test_examples, 1):
        query = example.get('query', '')
        keywords = example.get('keywords')
        expected = example.get('expected')
        
        try:
            # Run the agent
            result = await agent.run(query)
            response = str(result.output) if hasattr(result, 'output') else str(result)
            
            # Calculate score
            score = composite_metric(
                response=response,
                query=query,
                expected=expected,
                keywords=keywords
            )
            
            scores.append(score)
            results.append({
                'query': query,
                'response': response,
                'score': score
            })
            
            print(f"  [{i}/{len(test_examples)}] Score: {score:.2f} - {query[:50]}...")
            
        except Exception as e:
            print(f"  [{i}/{len(test_examples)}] Error: {e}")
            scores.append(0.0)
            results.append({
                'query': query,
                'response': f"Error: {e}",
                'score': 0.0
            })
    
    avg_score = sum(scores) / len(scores) if scores else 0.0
    
    metrics = {
        'average_score': avg_score,
        'min_score': min(scores) if scores else 0.0,
        'max_score': max(scores) if scores else 0.0,
        'num_tests': len(scores),
        'results': results
    }
    
    return metrics


async def compare_agent_configs(
    agent_name: str,
    config_index1: int,
    config_index2: int,
    test_examples: Optional[List[Dict[str, Any]]] = None,
    prompts_dir: Optional[Path] = None
):
    """
    Compare two agent configurations by evaluating them on test examples.
    
    Args:
        agent_name: Name of the agent
        config_index1: First configuration index (0-based)
        config_index2: Second configuration index (0-based)
        test_examples: Optional test examples (defaults to get_test_examples())
        prompts_dir: Directory containing prompt configurations
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    if test_examples is None:
        test_examples = get_test_examples()
    
    print(f"\n{'='*70}")
    print(f"Comparing Agent Configurations: {agent_name}")
    print(f"{'='*70}\n")
    
    # Load configurations
    config_file = prompts_dir / f"{agent_name}.json"
    if not config_file.exists():
        print(f"Configuration file not found: {config_file}")
        return
    
    with open(config_file, 'r') as f:
        configs = json.load(f)
    
    # Find the two configurations by index
    if config_index1 < 0 or config_index1 >= len(configs):
        print(f"Configuration index {config_index1} out of range")
        return
    if config_index2 < 0 or config_index2 >= len(configs):
        print(f"Configuration index {config_index2} out of range")
        return
    
    config1 = configs[config_index1]
    config2 = configs[config_index2]
    
    # Temporarily enable config1 and evaluate
    original_configs = [dict(cfg) for cfg in configs]  # Deep copy
    
    # Enable config1
    for idx, cfg in enumerate(configs):
        cfg['enabled'] = (idx == config_index1)
    with open(config_file, 'w') as f:
        json.dump(configs, f, indent=2)
    
    print(f"Evaluating Configuration #{config_index1}")
    print(f"  Model: {config1.get('model')}")
    metric1 = config1.get('metric')
    if metric1 is not None:
        print(f"  Optimization Metric: {metric1:.4f}")
    print(f"  Prompt: {config1.get('system_prompt', '')[:100]}...")
    metrics1 = await evaluate_agent_config(agent_name, test_examples, prompts_dir)
    
    # Enable config2
    for idx, cfg in enumerate(configs):
        cfg['enabled'] = (idx == config_index2)
    with open(config_file, 'w') as f:
        json.dump(configs, f, indent=2)
    
    print(f"\nEvaluating Configuration #{config_index2}")
    print(f"  Model: {config2.get('model')}")
    metric2 = config2.get('metric')
    if metric2 is not None:
        print(f"  Optimization Metric: {metric2:.4f}")
    print(f"  Prompt: {config2.get('system_prompt', '')[:100]}...")
    metrics2 = await evaluate_agent_config(agent_name, test_examples, prompts_dir)
    
    # Restore original configurations
    with open(config_file, 'w') as f:
        json.dump(original_configs, f, indent=2)
    
    # Print comparison
    print(f"\n{'='*70}")
    print("Comparison Results")
    print(f"{'='*70}\n")
    
    print(f"Configuration #{config_index1}:")
    print(f"  Average Score: {metrics1.get('average_score', 0.0):.3f}")
    print(f"  Min Score: {metrics1.get('min_score', 0.0):.3f}")
    print(f"  Max Score: {metrics1.get('max_score', 0.0):.3f}")
    
    print(f"\nConfiguration #{config_index2}:")
    print(f"  Average Score: {metrics2.get('average_score', 0.0):.3f}")
    print(f"  Min Score: {metrics2.get('min_score', 0.0):.3f}")
    print(f"  Max Score: {metrics2.get('max_score', 0.0):.3f}")
    
    diff = metrics2.get('average_score', 0.0) - metrics1.get('average_score', 0.0)
    percent_change = (diff / metrics1.get('average_score', 1.0)) * 100 if metrics1.get('average_score', 0.0) > 0 else 0
    
    print(f"\nDifference: {diff:+.3f} ({percent_change:+.1f}%)")
    
    if diff > 0:
        print(f"✓ Configuration #{config_index2} performs better!")
    elif diff < 0:
        print(f"✓ Configuration #{config_index1} performs better!")
    else:
        print("Both configurations perform equally.")
    
    print(f"\n{'='*70}\n")


async def main():
    """Main entry point for agent evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate agent configurations")
    parser.add_argument(
        "agent_name",
        help="Name of the agent to evaluate"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("INDEX1", "INDEX2"),
        type=int,
        help="Compare two configurations by index (0-based)"
    )
    
    args = parser.parse_args()
    
    if args.compare:
        await compare_agent_configs(
            agent_name=args.agent_name,
            config_name1=args.compare[0],
            config_name2=args.compare[1]
        )
    else:
        # Evaluate current enabled configuration
        test_examples = get_test_examples()
        metrics = await evaluate_agent_config(args.agent_name, test_examples)
        
        print(f"\n{'='*70}")
        print("Evaluation Results")
        print(f"{'='*70}\n")
        print(f"Agent: {args.agent_name}")
        print(f"Average Score: {metrics.get('average_score', 0.0):.3f}")
        print(f"Min Score: {metrics.get('min_score', 0.0):.3f}")
        print(f"Max Score: {metrics.get('max_score', 0.0):.3f}")
        print(f"Number of Tests: {metrics.get('num_tests', 0)}")
        print(f"\n{'='*70}\n")


if __name__ == "__main__":
    asyncio.run(main())

