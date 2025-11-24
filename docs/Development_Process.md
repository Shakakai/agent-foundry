# Development Process Guide

Complete end-to-end guide for building an agent from scratch to production.

## Overview

This guide walks through the complete development lifecycle:
1. Creating an agent from scratch
2. Generating initial dataset for evaluation
3. Creating custom metrics
4. Optimizing the prompt
5. Running the agent in production

## Step 1: Create an Agent from Scratch

### 1.1 Define Input/Output Types

Start by defining your structured types:

```python
# my_agent.py
from pydantic import BaseModel, Field

class AnalysisQuery(BaseModel):
    """Input type for analysis requests."""
    text: str = Field(description="The text to analyze")
    analysis_type: str = Field(description="Type of analysis: 'sentiment', 'summary', 'keywords'")

class AnalysisResult(BaseModel):
    """Output type for analysis results."""
    result: str = Field(description="The analysis result")
    confidence: float = Field(description="Confidence score 0-1")
    keywords: list[str] = Field(description="Extracted keywords")
```

### 1.2 Define Tools (Optional)

If your agent needs tools:

```python
def extract_keywords(text: str) -> list[str]:
    """Extract keywords from text."""
    # Your implementation
    words = text.lower().split()
    return [w for w in words if len(w) > 4]

def calculate_sentiment(text: str) -> float:
    """Calculate sentiment score."""
    # Your implementation
    positive_words = ["good", "great", "excellent"]
    negative_words = ["bad", "terrible", "awful"]
    # ... sentiment calculation
    return 0.5  # Example
```

### 1.3 Create the Agent

```python
from agent_foundry import TaskAgent

my_agent = TaskAgent(
    agent_name="text_analyzer",
    
    # System prompt
    system_prompt=(
        "You are an expert text analysis assistant.\n\n"
        "You can perform three types of analysis:\n"
        "1. Sentiment: Analyze the emotional tone\n"
        "2. Summary: Create a concise summary\n"
        "3. Keywords: Extract important keywords\n\n"
        "Use the provided tools when appropriate.\n\n"
        "Your response must include:\n"
        "- result: The analysis result\n"
        "- confidence: Your confidence level (0-1)\n"
        "- keywords: List of relevant keywords"
    ),
    
    # Model configuration
    default_model="openai:gpt-4o-mini",
    models=["openai:gpt-4o", "openai:gpt-4o-mini"],
    
    # Structured I/O
    deps_type=AnalysisQuery,
    result_type=AnalysisResult,
    
    # Tools
    tools=[extract_keywords, calculate_sentiment],
    
    # Optimization settings
    auto_mode="medium",
    temperature=0.7,
    max_tokens=2000
)
```

## Step 2: Generate Initial Dataset

### 2.1 Create Dataset File

Create `{AGENT_DATASETS_DIR}/text_analyzer.json`:

```json
{
  "training": [
    {
      "input": {
        "text": "This product is amazing! I love it so much.",
        "analysis_type": "sentiment"
      },
      "expected_output": {
        "result": "Positive sentiment detected",
        "confidence": 0.9,
        "keywords": ["product", "amazing", "love"]
      },
      "keywords": ["positive", "sentiment"]
    },
    {
      "input": {
        "text": "The weather today is sunny and warm.",
        "analysis_type": "summary"
      },
      "expected_output": {
        "result": "Today's weather is sunny and warm",
        "confidence": 0.95,
        "keywords": ["weather", "sunny", "warm"]
      },
      "keywords": ["weather", "summary"]
    },
    {
      "input": {
        "text": "Machine learning is a subset of artificial intelligence.",
        "analysis_type": "keywords"
      },
      "expected_output": {
        "result": "Key terms extracted",
        "confidence": 0.85,
        "keywords": ["machine learning", "artificial intelligence", "subset"]
      },
      "keywords": ["machine learning", "AI"]
    }
  ],
  "validation": [
    {
      "input": {
        "text": "I'm not sure about this decision.",
        "analysis_type": "sentiment"
      },
      "expected_output": {
        "result": "Neutral to slightly negative sentiment",
        "confidence": 0.7,
        "keywords": ["decision", "unsure"]
      },
      "keywords": ["neutral", "sentiment"]
    }
  ],
  "test": [
    {
      "input": {
        "text": "This is a comprehensive guide to Python programming.",
        "analysis_type": "summary"
      },
      "expected_output": {
        "result": "Guide about Python programming",
        "confidence": 0.9,
        "keywords": ["guide", "Python", "programming"]
      },
      "keywords": ["Python", "guide"]
    }
  ]
}
```

### 2.2 Dataset Best Practices

- **Training (60-70%)**: Diverse examples covering all use cases
- **Validation (20-30%)**: Examples for tuning during optimization
- **Test (10-20%)**: Held-out examples for final evaluation
- **Quality**: Ensure expected outputs are accurate
- **Diversity**: Cover edge cases and different scenarios

## Step 3: Create Custom Metrics

### 3.1 Define Metric Function

```python
def text_analyzer_metric(
    result_data: AnalysisResult,
    input_data: Optional[AnalysisQuery] = None,
    expected: Any = None,
    trace: Any = None,
    pred: Any = None,
    pred_trace: Any = None,
    pred_name: Optional[str] = None,
    **kwargs
) -> float:
    """
    Custom metric for text analyzer agent.
    
    Evaluates:
    - Result quality (40%)
    - Confidence accuracy (30%)
    - Keyword relevance (30%)
    """
    from agent_foundry.metrics_context import extract_context
    
    score = 0.0
    
    # Extract context data
    context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)
    
    # Check result quality (40%)
    if result_data.result and len(result_data.result) > 10:
        score += 0.4
    
    # Check confidence (30%)
    if 0 <= result_data.confidence <= 1:
        score += 0.15
        # Bonus for appropriate confidence levels
        if 0.7 <= result_data.confidence <= 0.95:
            score += 0.15
    
    # Check keywords (30%)
    if result_data.keywords and len(result_data.keywords) > 0:
        score += 0.2
        # Check keyword quality
        if len(result_data.keywords) >= 2:
            score += 0.1
    
    # Context-based adjustments
    if context:
        # Bonus for using tools
        if context.get_tool_call_count() > 0:
            score += 0.05
        
        # Penalty for high cost
        if context.get_llm_cost() > 0.05:
            score *= 0.95
    
    return min(score, 1.0)
```

### 3.2 Add Metric to Agent

```python
my_agent = TaskAgent(
    agent_name="text_analyzer",
    # ... other parameters
    optimization_metric=text_analyzer_metric
)
```

## Step 4: Optimize the Prompt

### 4.1 Baseline Evaluation

Evaluate performance before optimization:

```python
from agent_foundry import run_eval

# Load agent (datasets loaded automatically)
from my_agent import my_agent

# Baseline evaluation
baseline = await run_eval(
    my_agent,
    use_active_config=False,  # Use default prompt
    verbose=True
)

print(f"Baseline Average Score: {baseline['average_score']:.3f}")
print(f"Baseline Min Score: {baseline['min_score']:.3f}")
print(f"Baseline Max Score: {baseline['max_score']:.3f}")
```

### 4.2 Run Optimization

```python
from agent_foundry import run_optimize

# Run optimization
results = await run_optimize(
    my_agent,
    save_results=True,
    verbose=True
)

# Check results
if results.get('text_analyzer', {}).get('success'):
    print(f"✓ Optimization successful!")
    print(f"  Score: {results['text_analyzer']['metric_score']:.4f}")
    print(f"  Model: {results['text_analyzer']['model']}")
else:
    print(f"✗ Optimization failed: {results['text_analyzer'].get('error')}")
```

### 4.3 Post-Optimization Evaluation

```python
# Evaluate optimized performance
optimized = await run_eval(
    my_agent,
    use_active_config=True,  # Use optimized prompt
    verbose=True
)

print(f"Optimized Average Score: {optimized['average_score']:.3f}")
print(f"Improvement: {optimized['average_score'] - baseline['average_score']:+.3f}")
```

### 4.4 Review Optimized Prompt

Check the optimized configuration:

```python
config = my_agent.get_active_config()
if config:
    print(f"Optimized Model: {config['model']}")
    print(f"Optimized Prompt:\n{config['system_prompt']}")
    print(f"Metric Score: {config.get('metric', 'N/A')}")
```

## Step 5: Run in Production

### 5.1 Simple Usage

```python
from agent_foundry import run_agent
from my_agent import my_agent

# Run with optimized prompt (automatic)
result = await run_agent(
    my_agent,
    query="Analyze this text: 'I love this product!'",
    context={
        "text": "I love this product!",
        "analysis_type": "sentiment"
    }
)

print(f"Result: {result.data.result}")
print(f"Confidence: {result.data.confidence}")
print(f"Keywords: {result.data.keywords}")
```

### 5.2 Production Pattern

```python
import asyncio
from agent_foundry import run_agent
from my_agent import my_agent

async def analyze_text(text: str, analysis_type: str):
    """Production function for text analysis."""
    try:
        result = await run_agent(
            my_agent,
            query=f"Analyze this text with {analysis_type}",
            context={
                "text": text,
                "analysis_type": analysis_type
            }
        )
        return {
            "success": True,
            "result": result.data.result,
            "confidence": result.data.confidence,
            "keywords": result.data.keywords
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

# Usage
result = await analyze_text("This is great!", "sentiment")
print(result)
```

### 5.3 Error Handling

```python
async def safe_analyze(text: str, analysis_type: str, max_retries=3):
    """Production function with error handling."""
    for attempt in range(max_retries):
        try:
            result = await run_agent(
                my_agent,
                query=f"Analyze: {text}",
                context={"text": text, "analysis_type": analysis_type}
            )
            return result.data
        except Exception as e:
            if attempt == max_retries - 1:
                # Log error and return fallback
                print(f"Error after {max_retries} attempts: {e}")
                return {
                    "result": "Analysis unavailable",
                    "confidence": 0.0,
                    "keywords": []
                }
            await asyncio.sleep(2 ** attempt)  # Exponential backoff
```

## Complete Example

Here's a complete example putting it all together:

```python
# text_analyzer.py
from pydantic import BaseModel, Field
from agent_foundry import TaskAgent, run_agent, run_eval, run_optimize
from typing import Optional, Any

# 1. Define types
class AnalysisQuery(BaseModel):
    text: str = Field(description="The text to analyze")
    analysis_type: str = Field(description="Type of analysis")

class AnalysisResult(BaseModel):
    result: str = Field(description="The analysis result")
    confidence: float = Field(description="Confidence score")
    keywords: list[str] = Field(description="Extracted keywords")

# 2. Define metric
def analyzer_metric(result_data: AnalysisResult, expected: Any = None, **kwargs) -> float:
    score = 0.0
    if result_data.result and len(result_data.result) > 10:
        score += 0.4
    if 0 <= result_data.confidence <= 1:
        score += 0.3
    if result_data.keywords and len(result_data.keywords) > 0:
        score += 0.3
    return min(score, 1.0)

# 3. Create agent
text_analyzer = TaskAgent(
    agent_name="text_analyzer",
    system_prompt="You are an expert text analysis assistant...",
    default_model="openai:gpt-4o-mini",
    models=["openai:gpt-4o", "openai:gpt-4o-mini"],
    deps_type=AnalysisQuery,
    result_type=AnalysisResult,
    optimization_metric=analyzer_metric,
    auto_mode="medium"
)

# 4. Development workflow
async def develop_agent():
    # Baseline
    baseline = await run_eval(text_analyzer, use_active_config=False)
    print(f"Baseline: {baseline['average_score']:.3f}")
    
    # Optimize
    results = await run_optimize(text_analyzer, verbose=True)
    
    # Post-optimization
    optimized = await run_eval(text_analyzer, use_active_config=True)
    print(f"Optimized: {optimized['average_score']:.3f}")
    print(f"Improvement: {optimized['average_score'] - baseline['average_score']:+.3f}")
    
    # Test in production
    result = await run_agent(
        text_analyzer,
        query="Analyze this text",
        context={"text": "I love this!", "analysis_type": "sentiment"}
    )
    print(f"Production test: {result.data.result}")

# Run development
if __name__ == "__main__":
    import asyncio
    asyncio.run(develop_agent())
```

## Iterative Improvement

### 1. Collect Real-World Examples

After deployment, collect examples:
- Successful queries
- Failed queries
- Edge cases

### 2. Update Dataset

Add new examples to your dataset:

```json
{
  "training": [
    // ... existing examples
    {
      "input": {
        "text": "New real-world example",
        "analysis_type": "sentiment"
      },
      "expected_output": {
        "result": "Expected result",
        "confidence": 0.9,
        "keywords": ["keyword1", "keyword2"]
      },
      "keywords": ["relevant", "keywords"]
    }
  ]
}
```

### 3. Re-optimize

Re-run optimization with updated dataset:

```python
# Re-optimize with new data
results = await run_optimize(text_analyzer, verbose=True)
```

## Best Practices

1. **Start Simple**: Begin with basic functionality, iterate
2. **Test Thoroughly**: Evaluate before and after optimization
3. **Monitor Production**: Track performance and collect examples
4. **Iterate**: Continuously improve based on real-world usage
5. **Version Control**: Track all prompt versions and changes
6. **Document**: Document decisions and changes

## Next Steps

- Read [API Reference](API.md) for detailed API documentation
- See [Optimization Guide](Optimization.md) for advanced optimization
- Check [Agent Usage](Agent_Usage.md) for production patterns

