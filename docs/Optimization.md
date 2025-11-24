# Optimization Guide

Complete guide to optimizing agent prompts using DSPy GEPA (Genetic-Pareto) algorithm.

## Overview

AgentFoundry uses DSPy's GEPA optimizer to automatically improve agent prompts through genetic algorithms. The optimizer:

- Evolves prompt variations across multiple generations
- Tests prompts on training and validation data
- Selects the best-performing prompts based on your metrics
- Saves optimized prompts for production use

## Quick Start

### 1. Prepare Your Agent

Ensure your agent has:
- Training examples (for optimization)
- Validation examples (for tuning)
- A custom metric (optional, but recommended)

```python
from agent_foundry import TaskAgent

agent = TaskAgent(
    agent_name="my_agent",
    models=["openai:gpt-4o"],
    training_examples=[...],  # Required
    validation_examples=[...],  # Required
    optimization_metric=my_metric,  # Optional
    auto_mode="medium"  # Optimization mode
)
```

### 2. Run Optimization

```python
from agent_foundry import run_optimize

results = await run_optimize(agent, verbose=True)
```

Or using CLI:
```bash
python cli.py optimize my_agent --mode medium
```

### 3. Review Results

Optimized prompts are saved to `{AGENT_PROMPTS_DIR}/{agent_name}.json`:

```json
[
  {
    "system_prompt": "Original prompt...",
    "model": "openai:gpt-4o",
    "enabled": false,
    "metric": null
  },
  {
    "system_prompt": "Optimized prompt...",
    "model": "openai:gpt-4o",
    "enabled": true,
    "metric": 0.8542
  }
]
```

## Optimization Modes

### Light Mode

- **Iterations**: 2
- **Duration**: ~2-5 minutes
- **Use Case**: Quick testing, CI/CD validation

```python
agent.auto_mode = "light"
# or
results = await run_optimize(agent, auto_mode="light")
```

### Medium Mode (Default)

- **Iterations**: 10
- **Duration**: ~30 minutes
- **Use Case**: Standard optimization, balanced quality/speed

```python
agent.auto_mode = "medium"
```

### Heavy Mode

- **Iterations**: 20
- **Duration**: ~1-2 hours
- **Use Case**: Production optimization, maximum quality

```python
agent.auto_mode = "heavy"
```

### Custom Iterations

Override mode with specific iterations:

```python
agent.max_full_evals = 5  # Custom number
agent.auto_mode = None  # Disable auto mode
results = await run_optimize(agent)
```

## Building Agents for Optimization

### 1. Define Clear System Prompts

Start with a clear, descriptive system prompt:

```python
agent = TaskAgent(
    agent_name="math_agent",
    system_prompt=(
        "You are a helpful math assistant that uses tools to solve problems.\n\n"
        "IMPORTANT: You MUST use the provided math tools for calculations.\n\n"
        "Available tools:\n"
        "- add(a, b): Add two numbers\n"
        "- multiply(a, b): Multiply two numbers\n\n"
        "Your response must include:\n"
        "1. answer: The numerical result\n"
        "2. explanation: How you solved it\n"
        "3. steps: Calculation steps taken"
    ),
    # ...
)
```

### 2. Provide Tools

Tools help the optimizer understand agent capabilities:

```python
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

agent = TaskAgent(
    agent_name="math_agent",
    tools=[add, multiply],  # Optimizer will learn when to use tools
    # ...
)
```

### 3. Use Structured I/O

Structured types help the optimizer understand expected outputs:

```python
from pydantic import BaseModel, Field

class MathResult(BaseModel):
    answer: float = Field(description="The numerical answer")
    explanation: str = Field(description="Step-by-step explanation")
    steps: list[str] = Field(description="Calculation steps")

agent = TaskAgent(
    agent_name="math_agent",
    result_type=MathResult,  # Clear output structure
    # ...
)
```

### 4. Define Custom Metrics

Custom metrics guide optimization toward your goals:

```python
def math_metric(
    result_data: MathResult,
    expected: Any = None,
    trace: Any = None,
    pred: Any = None,
    **kwargs
) -> float:
    """Metric that rewards correct answers and tool usage."""
    from agent_foundry.metrics_context import extract_context
    
    score = 0.0
    
    # Check correctness
    if result_data.answer == expected:
        score += 0.7
    
    # Check explanation quality
    if len(result_data.explanation) > 10:
        score += 0.15
    
    # Check steps
    if len(result_data.steps) > 0:
        score += 0.15
    
    # Context-based adjustments
    context = extract_context(trace=trace, pred=pred)
    if context:
        # Bonus for using tools
        if context.get_tool_call_count() > 0:
            score += 0.05
    
    return min(score, 1.0)

agent = TaskAgent(
    agent_name="math_agent",
    optimization_metric=math_metric,
    # ...
)
```

## Training Data Best Practices

### Quality Over Quantity

- **10-20 high-quality examples** often outperform 100+ low-quality ones
- Focus on diverse, representative examples
- Include edge cases and challenging scenarios

### Dataset Structure

```json
{
  "training": [
    {
      "input": {"query": "What is 5 + 3?"},
      "expected_output": {"answer": 8},
      "keywords": ["8"]
    }
  ],
  "validation": [
    {
      "input": {"query": "What is 10 * 4?"},
      "expected_output": {"answer": 40},
      "keywords": ["40"]
    }
  ],
  "test": [
    {
      "input": {"query": "What is 15 + 7?"},
      "expected_output": {"answer": 22},
      "keywords": ["22"]
    }
  ]
}
```

### Data Split Recommendations

- **Training**: 60-70% of examples (for optimization)
- **Validation**: 20-30% of examples (for tuning)
- **Test**: 10-20% of examples (for final evaluation)

## Multi-Model Optimization

Optimize across multiple models simultaneously:

```python
agent = TaskAgent(
    agent_name="my_agent",
    models=[
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
        "openai:gpt-5"
    ],
    # ...
)

results = await run_optimize(agent)
# Creates optimized prompts for each model
```

The optimizer will:
1. Test each model separately
2. Find the best prompt for each model
3. Save separate configurations
4. Enable the best-performing configuration

## Context-Aware Optimization

Use context data (costs, timing, tool usage) in metrics:

```python
def cost_aware_metric(
    result_data: MyResultType,
    expected: Any = None,
    trace: Any = None,
    pred: Any = None,
    **kwargs
) -> float:
    from agent_foundry.metrics_context import extract_context
    
    # Base quality score
    quality = evaluate_quality(result_data, expected)
    
    # Extract context
    context = extract_context(trace=trace, pred=pred)
    if context:
        # Penalty for high cost
        cost = context.get_llm_cost()
        if cost > 0.10:  # More than 10 cents
            quality *= 0.95
        
        # Penalty for slow responses
        latency = context.get_latency_ms()
        if latency > 5000:  # More than 5 seconds
            quality *= 0.90
    
    return quality
```

## Optimization Workflow

### 1. Baseline Evaluation

Evaluate performance before optimization:

```python
from agent_foundry import run_eval

baseline = await run_eval(agent, use_active_config=False)
print(f"Baseline score: {baseline['average_score']:.3f}")
```

### 2. Run Optimization

```python
results = await run_optimize(agent, verbose=True)
```

### 3. Post-Optimization Evaluation

Evaluate optimized performance:

```python
optimized = await run_eval(agent, use_active_config=True)
print(f"Optimized score: {optimized['average_score']:.3f}")
```

### 4. Compare Results

```python
improvement = optimized['average_score'] - baseline['average_score']
print(f"Improvement: {improvement:+.3f}")
```

### 5. Enable Best Configuration

The best configuration is automatically enabled. To manually enable a different one:

```python
from agent_foundry.prompt_manager import enable_config

enable_config(agent.agent_name, config_index=2)
```

## Advanced Techniques

### Tool-Aware Optimization

The optimizer understands your tools and learns when to use them:

```python
def search_database(query: str) -> list[dict]:
    """Search the customer database."""
    # ...

def create_ticket(title: str, description: str) -> str:
    """Create a support ticket."""
    # ...

agent = TaskAgent(
    agent_name="support_agent",
    tools=[search_database, create_ticket],
    # Optimizer will learn tool usage patterns
    # ...
)
```

### Iterative Refinement

1. Run initial optimization
2. Review optimized prompts
3. Add examples where optimization failed
4. Re-run optimization

```python
# First pass
results1 = await run_optimize(agent, auto_mode="light")

# Review results, add more training examples
agent.training_examples.extend(new_examples)

# Second pass with more data
results2 = await run_optimize(agent, auto_mode="medium")
```

### A/B Testing

Test multiple optimized configurations:

```python
# Optimize with different settings
agent1.auto_mode = "light"
results1 = await run_optimize(agent1)

agent2.auto_mode = "heavy"
results2 = await run_optimize(agent2)

# Compare performance
metrics1 = await run_eval(agent1)
metrics2 = await run_eval(agent2)
```

## Troubleshooting

### Poor Optimization Results

**Symptoms:** Low metric scores, no improvement

**Solutions:**
- Add more diverse training examples
- Adjust metric weights
- Try different models
- Increase iterations (use heavy mode)
- Review system prompt clarity

### Optimization Takes Too Long

**Symptoms:** Very slow optimization

**Solutions:**
- Use light mode for testing
- Reduce training examples (10-15 is often enough)
- Optimize one agent at a time
- Use faster models (gpt-4o-mini instead of gpt-4o)

### Agent Errors After Optimization

**Symptoms:** Agent fails with optimized prompt

**Solutions:**
- Review optimized prompt for invalid instructions
- Check if prompt is too long
- Test with simple queries first
- Revert to original prompt if needed

### No Improvement

**Symptoms:** Optimized score same or worse than baseline

**Solutions:**
- Check metric implementation
- Verify training data quality
- Try different optimization modes
- Review system prompt - may already be optimal

## Best Practices

1. **Start Small**: Begin with light mode and 10-15 examples
2. **Iterate**: Add examples where optimization fails
3. **Version Control**: Track all prompt versions in JSON files
4. **Monitor Production**: Collect real-world examples for future optimization
5. **Test Thoroughly**: Always evaluate before enabling optimized prompts
6. **Document Changes**: Note why prompts were changed

## Next Steps

- Read [Evaluation Guide](Evaluation.md) for metrics and testing
- See [Development Process](Development_Process.md) for complete workflow
- Check [API Reference](API.md) for programmatic usage

