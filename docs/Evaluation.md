# Evaluation Guide

Complete guide to setting up datasets, creating metrics, and evaluating agent performance.

## Overview

AgentFoundry provides a comprehensive evaluation system that:
- Supports structured and legacy dataset formats
- Enables custom metrics for domain-specific evaluation
- Tracks context data (costs, timing, tool usage)
- Provides detailed evaluation reports

## Dataset Setup

### Dataset File Structure

Datasets are JSON files named `{agent_name}.json` in the `AGENT_DATASETS_DIR` directory:

```json
{
  "training": [...],    // Examples for optimization
  "validation": [...],  // Examples for validation during optimization
  "test": [...]        // Examples for final evaluation
}
```

### Structured Format (Recommended)

Matches your agent's `deps_type` and `result_type`:

#### TaskAgent Format

```json
{
  "training": [
    {
      "input": {
        "query": "What is 5 + 3?",
        "additional_field": "optional context"
      },
      "expected_output": {
        "answer": 8,
        "explanation": "Added 5 and 3 to get 8",
        "steps": ["Used add(5, 3)", "Result is 8"]
      },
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

**Fields:**
- `input`: Dictionary matching your agent's `deps_type` structure
- `expected_output`: Dictionary matching your agent's `result_type` structure
- `keywords`: List of keywords for basic metric evaluation (optional)

#### ChatAgent Format

```json
{
  "training": [
    {
      "input": {
        "conversation_history": [
          {"role": "user", "content": "I need help"},
          {"role": "assistant", "content": "I'd be happy to help!"}
        ],
        "user_message": "I forgot my password"
      },
      "expected_output": {
        "response": "I can help you reset your password...",
        "response_type": "troubleshooting",
        "follow_up_needed": true,
        "suggested_actions": ["Check your email", "Click reset link"]
      },
      "keywords": ["password", "reset", "email"]
    }
  ]
}
```

**Fields:**
- `input.conversation_history`: List of previous messages (optional, can be empty)
- `input.user_message`: The current user message
- `expected_output`: Dictionary matching your agent's `result_type` structure
- `keywords`: List of keywords for evaluation (optional)

### Legacy Format

Simple format for backward compatibility:

```json
{
  "training": [
    {
      "query": "What is 5 + 3?",
      "expected": "8",
      "keywords": ["8"],
      "context": null
    }
  ]
}
```

**Fields:**
- `query`: The question or task (string)
- `expected`: The expected answer (string or simple value)
- `keywords`: List of keywords to check for (optional)
- `context`: Additional context (optional)

### Dataset Normalization

AgentFoundry automatically normalizes structured datasets to the format used internally. You can use either format - the system handles conversion automatically.

## Creating Datasets

### Step 1: Define Your Agent Types

First, define your input/output types:

```python
from pydantic import BaseModel, Field

class MathQuery(BaseModel):
    query: str = Field(description="The mathematical problem")

class MathResult(BaseModel):
    answer: float = Field(description="The numerical answer")
    explanation: str = Field(description="Step-by-step explanation")
    steps: list[str] = Field(description="Calculation steps")
```

### Step 2: Create Dataset File

Create `{agent_name}.json` in your datasets directory:

```json
{
  "training": [
    {
      "input": {"query": "What is 5 + 3?"},
      "expected_output": {
        "answer": 8,
        "explanation": "Added 5 and 3 to get 8",
        "steps": ["Used add(5, 3)", "Result is 8"]
      },
      "keywords": ["8"]
    },
    {
      "input": {"query": "What is 10 * 4?"},
      "expected_output": {
        "answer": 40,
        "explanation": "Multiplied 10 by 4 to get 40",
        "steps": ["Used multiply(10, 4)", "Result is 40"]
      },
      "keywords": ["40"]
    }
  ],
  "validation": [
    {
      "input": {"query": "What is 15 - 7?"},
      "expected_output": {
        "answer": 8,
        "explanation": "Subtracted 7 from 15 to get 8",
        "steps": ["Used subtract(15, 7)", "Result is 8"]
      },
      "keywords": ["8"]
    }
  ],
  "test": [
    {
      "input": {"query": "What is 20 / 4?"},
      "expected_output": {
        "answer": 5,
        "explanation": "Divided 20 by 4 to get 5",
        "steps": ["Used divide(20, 4)", "Result is 5"]
      },
      "keywords": ["5"]
    }
  ]
}
```

### Step 3: Load Datasets

Datasets are automatically loaded when you create an agent:

```python
from agent_foundry import TaskAgent

agent = TaskAgent(
    agent_name="math_agent",
    # Datasets automatically loaded from {AGENT_DATASETS_DIR}/math_agent.json
    result_type=MathResult,
    models=["openai:gpt-4o"]
)

print(f"Training examples: {len(agent.training_examples)}")
print(f"Validation examples: {len(agent.validation_examples)}")
print(f"Test examples: {len(agent.test_examples)}")
```

## Metrics

### Built-in Metrics

#### composite_metric()

Combines quality, conciseness, and relevance:

```python
from agent_foundry.metrics import composite_metric

score = composite_metric(
    result_data=result.data,
    input_data=input_data,
    expected=expected_value,
    keywords=["keyword1", "keyword2"],
    trace=trace,  # Optional DSPy context
    pred=pred
)
```

**Components:**
- **Quality**: Response completeness and professionalism
- **Conciseness**: Appropriate length
- **Relevance**: Alignment with query and keywords

### Custom Metrics

Create domain-specific metrics:

```python
def math_agent_metric(
    result_data: MathResult,
    input_data: Optional[MathQuery] = None,
    expected: Any = None,
    trace: Any = None,
    pred: Any = None,
    pred_trace: Any = None,
    pred_name: Optional[str] = None,
    **kwargs
) -> float:
    """
    Custom metric for math agent.
    
    Returns score between 0.0 and 1.0
    """
    from agent_foundry.metrics_context import extract_context
    
    score = 0.0
    
    # Extract context data (costs, timing, tool usage)
    context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)
    
    # Check correctness (70% of score)
    if expected is not None and result_data.answer is not None:
        try:
            expected_val = float(expected)
            answer_val = float(result_data.answer)
            if abs(answer_val - expected_val) < 0.01:
                score += 0.7
            else:
                # Partial credit if close
                difference = abs(answer_val - expected_val)
                if difference < abs(expected_val) * 0.1:  # Within 10%
                    score += 0.3
        except (ValueError, TypeError):
            pass
    
    # Check explanation quality (15% of score)
    if len(result_data.explanation) > 5:
        score += 0.15
    
    # Check steps (15% of score)
    if len(result_data.steps) > 0:
        score += 0.15
    
    # Context-based adjustments
    if context:
        # Bonus for using tools (math agent should use calculation tools)
        if context.get_tool_call_count() > 0:
            score += 0.05
        
        # Penalty for excessive cost
        if context.get_llm_cost() > 0.05:  # More than 5 cents
            score *= 0.95
        
        # Penalty for slow responses
        if context.get_latency_ms() > 5000:  # More than 5 seconds
            score *= 0.95
    
    return min(score, 1.0)
```

### Metric Best Practices

1. **Return 0.0 to 1.0**: All metrics should return scores in this range
2. **Handle Missing Data**: Check for None values before accessing
3. **Use Context Data**: Leverage costs, timing, and tool usage when available
4. **Document Thresholds**: Clearly document what values trigger bonuses/penalties
5. **Test Without Context**: Ensure metrics work even when context is unavailable

## Context Data

### MetricsContext

Access detailed execution context:

```python
from agent_foundry.metrics_context import extract_context, MetricsContext

def my_metric(result_data, expected, trace=None, pred=None, **kwargs):
    # Extract context
    context = extract_context(trace=trace, pred=pred)
    
    if context:
        # Get costs
        cost = context.get_llm_cost()  # float: USD
        
        # Get token usage
        tokens = context.get_total_tokens()  # int
        
        # Get latency
        latency = context.get_latency_ms()  # float: milliseconds
        
        # Get tool usage
        tool_count = context.get_tool_call_count()  # int
        
        # Get comprehensive info
        info = context.get_model_info()  # Dict with all details
```

### Context-Aware Metrics

Use context for cost and latency optimization:

```python
def cost_aware_metric(result_data, expected, trace=None, pred=None, **kwargs):
    context = extract_context(trace=trace, pred=pred)
    
    # Base quality score
    quality = evaluate_quality(result_data, expected)
    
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

## Running Evaluations

### Programmatic Evaluation

```python
from agent_foundry import run_eval

# Evaluate on test examples
metrics = await run_eval(
    metadata=agent,
    use_test_examples=True,  # Use test_examples (True) or validation_examples (False)
    verbose=True
)

print(f"Average Score: {metrics['average_score']:.3f}")
print(f"Min Score: {metrics['min_score']:.3f}")
print(f"Max Score: {metrics['max_score']:.3f}")
print(f"Tests Run: {metrics['num_tests']}")

# Access individual results
for result in metrics['results']:
    print(f"Query: {result['query']}")
    print(f"Response: {result['response']}")
    print(f"Score: {result['score']:.3f}")
```

### CLI Evaluation

```bash
# Evaluate agent
python cli.py eval basic_agent

# Or using Makefile
make agent-eval AGENT=basic_agent
```

### Evaluation Workflow

1. **Baseline Evaluation**: Evaluate before optimization
   ```python
   baseline = await run_eval(agent, use_active_config=False)
   ```

2. **Optimize**: Run optimization
   ```python
   results = await run_optimize(agent)
   ```

3. **Post-Optimization Evaluation**: Evaluate after optimization
   ```python
   optimized = await run_eval(agent, use_active_config=True)
   ```

4. **Compare**: Calculate improvement
   ```python
   improvement = optimized['average_score'] - baseline['average_score']
   print(f"Improvement: {improvement:+.3f}")
   ```

## Dataset Best Practices

### Data Quality

1. **Diverse Examples**: Cover different use cases and edge cases
2. **Representative**: Examples should reflect real-world usage
3. **Accurate Expected Outputs**: Ensure expected outputs are correct
4. **Appropriate Keywords**: Include relevant keywords for evaluation

### Data Split

- **Training (60-70%)**: Examples for optimization
- **Validation (20-30%)**: Examples for tuning during optimization
- **Test (10-20%)**: Examples for final evaluation (held out)

### Size Guidelines

- **Minimum**: 5-10 examples per split
- **Recommended**: 20-30 training, 5-10 validation, 5-10 test
- **Large Scale**: 100+ training examples for complex agents

## Example: Complete Evaluation Setup

```python
from agent_foundry import TaskAgent, run_eval, run_optimize
from pydantic import BaseModel, Field

# 1. Define types
class MathResult(BaseModel):
    answer: float = Field(description="The numerical answer")
    explanation: str = Field(description="Step-by-step explanation")

# 2. Define metric
def math_metric(result_data: MathResult, expected: Any = None, **kwargs) -> float:
    score = 0.0
    if result_data.answer == expected:
        score += 0.7
    if len(result_data.explanation) > 10:
        score += 0.3
    return score

# 3. Create agent (datasets loaded automatically)
agent = TaskAgent(
    agent_name="math_agent",
    result_type=MathResult,
    models=["openai:gpt-4o"],
    optimization_metric=math_metric
)

# 4. Baseline evaluation
baseline = await run_eval(agent, use_active_config=False)
print(f"Baseline: {baseline['average_score']:.3f}")

# 5. Optimize
results = await run_optimize(agent)

# 6. Post-optimization evaluation
optimized = await run_eval(agent, use_active_config=True)
print(f"Optimized: {optimized['average_score']:.3f}")
print(f"Improvement: {optimized['average_score'] - baseline['average_score']:+.3f}")
```

## Next Steps

- Read [Optimization Guide](Optimization.md) for prompt optimization
- See [Development Process](Development_Process.md) for complete workflow
- Check [API Reference](API.md) for detailed API documentation

