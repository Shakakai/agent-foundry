# Agent Optimization with DSPY GEPA

This directory contains the infrastructure for optimizing agent prompts using DSPY's GEPA (Genetic-Pareto) optimizer.

## Overview

The optimization system automatically:
1. Discovers all agents in the `agents/` directory
2. Loads training and validation datasets
3. Runs GEPA optimization using genetic algorithms to evolve system prompts
4. Saves optimized prompts back to the `prompts/` directory in the standard JSON format

**Why GEPA?** GEPA is DSPY's most advanced optimizer, using genetic algorithms with Pareto optimization to evolve prompts across multiple generations, often outperforming other optimization approaches.

## Quick Start

### Optimize All Agents

```bash
make optimize
```

This will optimize all agents using the default model (`openai:gpt-4o`).

### Optimize a Specific Agent

```bash
make optimize-agent AGENT=basic_agent
```

### Optimize with Different Models

```bash
make optimize-models MODELS="openai:gpt-4o openai:gpt-4o-mini"
```

### Advanced Options

For more control, run the optimization script directly:

```bash
uv run python -m optimize.optimize_agents \
  --agents basic_agent another_agent \
  --models openai:gpt-4o anthropic:claude-3-5-sonnet \
  --num-candidates 15 \
  --max-bootstrapped-demos 5 \
  --max-labeled-demos 7
```

## Components

### `agent_discovery.py`
Automatically discovers agents defined in the `agents/` directory and their corresponding configuration files.

### `dataset.py`
Contains training, validation, and test datasets used for optimization. **Customize these examples** to match your specific use case:

- `get_training_examples()` - Examples used to optimize prompts
- `get_validation_examples()` - Examples used to evaluate during optimization
- `get_test_examples()` - Examples for final evaluation

### `metrics.py`
Evaluation metrics for measuring agent performance. Current metrics include:

- **Response Quality**: Checks for completeness, proper formatting, and content
- **Conciseness**: Evaluates response length relative to ideal
- **Relevance**: Measures how well the response addresses the query
- **Composite Metric**: Weighted combination of all metrics

**Customize these metrics** based on your specific requirements.

### `optimize_agents.py`
Main optimization script that orchestrates the GEPA process:

1. Loads agent configurations
2. Sets up DSPY with the specified model
3. Prepares datasets
4. Runs GEPA optimization with genetic algorithms
5. Saves optimized prompts to JSON files

### `pydantic_agent_baselm.py`
Adapter that allows pydantic-ai agents to work with DSPY's optimization framework.

## Output Format

Optimized prompts are saved to `prompts/<agent_name>.json` in the following format:

```json
[
  {
    "name": "basic_agent_v1",
    "system_prompt": "Original prompt...",
    "model": "openai:gpt-4o",
    "enabled": true
  },
  {
    "name": "basic_agent_optimized_openai_gpt-4o",
    "system_prompt": "Optimized prompt...",
    "model": "openai:gpt-4o",
    "enabled": false
  }
]
```

Optimized configurations are added to the existing file with `enabled: false` by default. To use an optimized prompt, set its `enabled` field to `true` and set all others to `false`.

## Customization Guide

### 1. Update Training Data

Edit `dataset.py` to include examples relevant to your agents:

```python
def get_training_examples():
    return [
        {
            "query": "Your specific query...",
            "keywords": ["expected", "keywords"],
            "context": "Any additional context"
        },
        # Add more examples...
    ]
```

### 2. Customize Metrics

Modify `metrics.py` to implement domain-specific evaluation:

```python
def custom_metric(response: str, expected: Any = None) -> float:
    """Your custom evaluation logic"""
    score = 0.0
    # Add your evaluation logic
    return score
```

Then update the `create_metric()` function in `optimize_agents.py` to use your metric.

### 3. Adjust Optimization Parameters

The GEPA optimizer accepts several parameters:

- `breadth` (num_candidates): Number of prompt variations per generation (default: 10)
- `depth`: Number of optimization iterations/generations (default: 3)
- `max_bootstrapped_demos`: Maximum bootstrapped examples (default: 3)
- `max_labeled_demos`: Maximum labeled examples (default: 5)
- `init_temperature`: Initial sampling temperature (default: 1.4)

Increase these for more thorough optimization (takes longer) or decrease for faster results. GEPA's genetic approach evolves prompts across multiple generations.

### 4. Add New Agents

To add a new agent for optimization:

1. Create the agent in `agents/<agent_name>.py`:
   ```python
   from optimize.agent_wrapper import ConfiguredAgent
   
   my_agent = ConfiguredAgent('my_agent')
   ```

2. Create configuration in `prompts/my_agent.json`:
   ```json
   [
     {
       "name": "my_agent_v1",
       "system_prompt": "Your prompt here...",
       "model": "openai:gpt-4o",
       "enabled": true
     }
   ]
   ```

3. Run optimization:
   ```bash
   make optimize-agent AGENT=my_agent
   ```

## Best Practices

1. **Start Small**: Begin with 5-10 high-quality training examples
2. **Iterate**: Review optimized prompts and add more examples to improve results
3. **Test Thoroughly**: Always test optimized prompts on held-out test data
4. **Version Control**: Keep different versions of prompts in the JSON configuration
5. **Document Changes**: Add notes in the `name` field to track optimization runs

## Troubleshooting

### "No enabled configuration found"
Make sure at least one configuration in your agent's JSON file has `"enabled": true`.

### "Module not found" errors
Ensure you're running commands from the project root and have activated the environment.

### Optimization takes too long
Reduce `num_candidates`, `max_bootstrapped_demos`, or use fewer training examples.

### Poor optimization results
- Add more diverse training examples
- Adjust metric weights in `metrics.py`
- Try different models
- Increase `num_candidates` for more exploration

## References

- [DSPY Documentation](https://dspy-docs.vercel.app/)
- [DSPY GitHub - GEPA Optimizer](https://github.com/stanfordnlp/dspy)
- [Pydantic AI Documentation](https://ai.pydantic.dev/)

