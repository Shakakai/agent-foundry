# API Reference

Complete API documentation for AgentFoundry, covering all classes, functions, and types.

## Table of Contents

1. [Core Classes](#core-classes)
2. [Core Functions](#core-functions)
3. [Agent Types](#agent-types)
4. [Metrics](#metrics)
5. [Discovery](#discovery)
6. [Telemetry](#telemetry)

## Core Classes

### TaskAgent

A specialized agent class for task-oriented agents with structured outputs.

```python
from agent_foundry import TaskAgent
from pydantic import BaseModel, Field

class MathResult(BaseModel):
    answer: float = Field(description="The numerical answer")
    explanation: str = Field(description="Step-by-step explanation")

agent = TaskAgent(
    agent_name="math_solver",
    system_prompt="You are a helpful math assistant.",
    default_model="openai:gpt-4o-mini",
    models=["openai:gpt-4o", "openai:gpt-4o-mini"],
    result_type=MathResult,  # REQUIRED for TaskAgent
    deps_type=MathQuery,     # Optional structured input
    tools=[add, multiply],   # Optional tools
    temperature=0.7,
    max_tokens=2000,
    retries=2,
    optimization_metric=my_metric,  # Optional custom metric
    auto_mode="medium"  # Optimization mode: "light", "medium", "heavy"
)
```

**Key Requirements:**
- `result_type` is **required** - must be a Pydantic BaseModel
- `agent_name` must be unique
- `models` list must contain at least one model
- Datasets are automatically loaded from `{agent_name}.json` in `AGENT_DATASETS_DIR`

### ChatAgent

A specialized agent class for conversational agents with message history support.

```python
from agent_foundry import ChatAgent

agent = ChatAgent(
    agent_name="support_agent",
    system_prompt="You are a helpful customer support agent.",
    default_model="openai:gpt-4o",
    models=["openai:gpt-4o"],
    result_type=SupportResponse,  # Optional structured output
    tools=[search_database, create_ticket],  # Optional tools
    temperature=0.7
)
```

**Key Features:**
- Supports conversation history across multiple turns
- `result_type` is optional (can return plain text)
- Automatically handles message history management

### AgentMetadata

Base class for agent configuration. `TaskAgent` and `ChatAgent` are recommended for most use cases.

```python
from agent_foundry import AgentMetadata

agent = AgentMetadata(
    agent_name="my_agent",
    agent_type="task",  # or "chat"
    system_prompt="...",
    default_model="openai:gpt-4o",
    models=["openai:gpt-4o"],
    result_type=MyResultType,  # Required for task agents
    # ... other parameters
)
```

#### AgentMetadata Methods

##### `to_pydantic_ai_kwargs(config: Optional[Dict] = None) -> Dict[str, Any]`

Converts metadata to kwargs for creating a pydantic-ai Agent.

```python
kwargs = agent.to_pydantic_ai_kwargs()
# Returns: {
#     "model": "openai:gpt-4o",
#     "system_prompt": "...",
#     "tools": [...],
#     "retries": 2
# }
```

##### `get_active_config() -> Optional[Dict[str, Any]]`

Loads the currently enabled configuration from the JSON file.

```python
config = agent.get_active_config()
if config:
    print(f"Model: {config['model']}")
    print(f"Prompt: {config['system_prompt']}")
```

##### `get_active_model() -> Optional[str]`

Gets the model from the active configuration.

```python
model = agent.get_active_model() or agent.default_model
```

##### `is_task_agent() -> bool`

Returns `True` if this is a task agent.

##### `is_chat_agent() -> bool`

Returns `True` if this is a chat agent.

##### `update_from_active_config() -> bool`

Updates the metadata instance with values from the active config.

```python
if agent.update_from_active_config():
    print("Updated from active configuration")
```

## Core Functions

### run_agent()

Universal agent runner that automatically dispatches to the correct handler.

```python
from agent_foundry import run_agent

# For TaskAgent
result = await run_agent(
    task_agent,
    query="What is 15 + 7?",
    context=structured_context,  # Optional structured input
    config=optional_config  # Optional specific config
)

# For ChatAgent
result = await run_agent(
    chat_agent,
    query="I need help",
    message_history=previous_messages,  # Optional conversation history
    config=optional_config
)
```

**Parameters:**
- `metadata`: TaskAgent, ChatAgent, or AgentMetadata instance
- `query`: The query/prompt or user message
- `context`: Optional structured context for TaskAgent (deps_type instance or dict)
- `message_history`: Optional message history for ChatAgent (list from `result.all_messages()`)
- `config`: Optional specific config dict. If None, uses enabled config from JSON.

**Returns:** Agent response object with:
- `result.output`: Plain text output
- `result.data`: Structured output (if result_type is defined)
- `result.all_messages()`: Full message history (for chat agents)

### run_task_agent()

Execute a task agent with structured output.

```python
from agent_foundry.agent_runner import run_task_agent

result = await run_task_agent(
    metadata=task_agent,
    query="What is 15 + 7?",
    context=structured_context,  # Optional
    config=optional_config  # Optional
)

print(result.data.answer)  # Access structured output
```

### run_chat_agent()

Execute a chat agent with message history support.

```python
from agent_foundry.agent_runner import run_chat_agent

# First turn
result1 = await run_chat_agent(
    metadata=chat_agent,
    user_message="I need help with my password"
)

# Continue conversation
history = result1.all_messages()
result2 = await run_chat_agent(
    metadata=chat_agent,
    user_message="I tried resetting but didn't get the email",
    message_history=history
)
```

### run_eval()

Evaluate an agent's performance on test examples.

```python
from agent_foundry import run_eval

metrics = await run_eval(
    metadata=agent,
    config=optional_config,  # Optional specific config
    use_test_examples=True,  # Use test_examples (True) or validation_examples (False)
    verbose=True  # Print detailed results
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

**Returns:** Dictionary with:
- `average_score`: Mean score across all examples
- `min_score`: Minimum score
- `max_score`: Maximum score
- `num_tests`: Number of test examples
- `results`: List of individual result dictionaries

### run_optimize()

Optimize agent prompts using DSPy GEPA optimizer.

```python
from agent_foundry import run_optimize

# Optimize single agent
results = await run_optimize(
    metadata=agent,
    save_results=True,  # Save to JSON file
    verbose=True  # Print progress
)

# Optimize multiple agents
results = await run_optimize(
    metadata=[agent1, agent2, agent3],
    save_results=True,
    verbose=True
)

# Check results
for agent_name, result in results.items():
    if result.get('success'):
        print(f"✓ {agent_name}: {result['metric_score']:.4f}")
        print(f"  Model: {result['model']}")
    else:
        print(f"✗ {agent_name}: {result.get('error', 'Unknown error')}")
```

**Parameters:**
- `metadata`: Single AgentMetadata or list of AgentMetadata instances
- `save_results`: If True, saves optimized prompts to JSON files
- `verbose`: If True, prints progress information

**Returns:** Dictionary mapping agent names to results:
```python
{
    'agent_name': {
        'success': bool,
        'optimized_prompt': str,
        'metric_score': float,
        'model': str
    }
}
```

### discover_agents()

Automatically discover agents from modules specified in `AGENT_MODULES` environment variable.

```python
from agent_foundry import discover_agents

agents = discover_agents()
# Returns: Dict[str, AgentMetadata]

for name, agent in agents.items():
    print(f"Found agent: {name}")
    print(f"  Type: {agent.agent_type}")
    print(f"  Models: {agent.models}")
```

**Environment Variable:**
- `AGENT_MODULES`: Comma-separated list of Python module paths
  - Example: `export AGENT_MODULES=examples.agents,myproject.agents`

**Returns:** Dictionary mapping agent names to AgentMetadata instances

**Raises:** `ValueError` if `AGENT_MODULES` is not set

## Agent Types

### Task Agents

Task agents are designed for specific, well-defined tasks with structured outputs.

**Characteristics:**
- Must have `result_type` defined (Pydantic BaseModel)
- Single-turn interactions (no conversation history)
- Structured input/output via `deps_type` and `result_type`
- Best for: calculations, data extraction, classification, etc.

**Example:**
```python
from agent_foundry import TaskAgent
from pydantic import BaseModel

class AnalysisResult(BaseModel):
    summary: str
    confidence: float
    recommendations: list[str]

agent = TaskAgent(
    agent_name="analyzer",
    result_type=AnalysisResult,  # REQUIRED
    models=["openai:gpt-4o"]
)

result = await run_agent(agent, "Analyze this data...")
print(result.data.summary)
print(result.data.confidence)
```

### Chat Agents

Chat agents are designed for interactive conversations with message history.

**Characteristics:**
- `result_type` is optional (can return plain text)
- Multi-turn conversations with history
- Maintains context across messages
- Best for: customer support, chatbots, interactive assistants

**Example:**
```python
from agent_foundry import ChatAgent

agent = ChatAgent(
    agent_name="support",
    models=["openai:gpt-4o"]
)

# First turn
result1 = await run_agent(agent, "I need help")
history = result1.all_messages()

# Continue conversation
result2 = await run_agent(
    agent,
    "Tell me more",
    message_history=history
)
```

## Metrics

### Custom Metrics

Define custom evaluation metrics for your agents:

```python
def my_metric(
    result_data: MyResultType,
    input_data: Optional[MyInputType] = None,
    expected: Any = None,
    trace: Any = None,
    pred: Any = None,
    pred_trace: Any = None,
    pred_name: Optional[str] = None,
    **kwargs
) -> float:
    """
    Custom metric function.
    
    Args:
        result_data: The agent's structured output
        input_data: The structured input (optional)
        expected: Expected value from dataset
        trace: Full execution trace from DSPy (for context)
        pred: Prediction object from DSPy
        pred_trace: Predictor-specific trace
        pred_name: Name of the predictor
        **kwargs: Additional arguments (keywords, query, response)
    
    Returns:
        Score between 0.0 and 1.0
    """
    from agent_foundry.metrics_context import extract_context
    
    score = 0.0
    
    # Extract context data (costs, timing, tool usage)
    context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)
    
    # Evaluate correctness
    if result_data.answer == expected:
        score += 0.7
    
    # Evaluate quality
    if len(result_data.explanation) > 10:
        score += 0.3
    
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

### Built-in Metrics

#### composite_metric()

Combines quality, conciseness, and relevance metrics:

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

**Context Data Support:**
- Automatically extracts costs, timing, and tool usage
- Applies penalties for high costs (>10 cents) or slow responses (>10 seconds)
- Provides bonuses for appropriate tool usage

### MetricsContext

Access detailed context data from DSPy:

```python
from agent_foundry.metrics_context import extract_context, MetricsContext

context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)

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

## Discovery

### discover_agents()

Discovers all agents from configured modules:

```python
from agent_foundry import discover_agents

# Requires AGENT_MODULES environment variable
# export AGENT_MODULES=examples.agents,myproject.agents

agents = discover_agents()
# Returns: Dict[str, AgentMetadata]

for name, agent in agents.items():
    print(f"{name}: {agent.agent_type}")
```

## Telemetry

### configure_telemetry()

Configure telemetry provider:

```python
from agent_foundry import configure_telemetry

# Set AGENT_TELEMETRY_PROVIDER=logfire in .env
telemetry = configure_telemetry(provider="logfire")
telemetry.instrument_pydantic_ai()
```

**Providers:**
- `"logfire"`: Pydantic Logfire observability
- `"console"`: Simple console logging
- `"disabled"`: No telemetry (default)

### get_telemetry()

Get the current telemetry instance:

```python
from agent_foundry import get_telemetry

telemetry = get_telemetry()
if telemetry:
    telemetry.log_event("custom_event", {"key": "value"})
```

## Types

### ChatMessage

Type for individual chat messages:

```python
from agent_foundry import ChatMessage

message = ChatMessage(role="user", content="Hello!")
# role: "user", "assistant", or "system"
```

### ConversationHistory

Type for managing conversation history:

```python
from agent_foundry import ConversationHistory

history = ConversationHistory()
history.add_user_message("I need help")
history.add_assistant_message("I'm here to help!")

# Convert to pydantic-ai format
messages = history.to_pydantic_ai_format()
```

## Configuration Management

### Prompt Configuration Files

Optimized prompts are stored in JSON files at `{AGENT_PROMPTS_DIR}/{agent_name}.json`:

```json
[
  {
    "system_prompt": "Original prompt",
    "model": "openai:gpt-4o",
    "enabled": false,
    "metric": null
  },
  {
    "system_prompt": "Optimized prompt",
    "model": "openai:gpt-4o",
    "enabled": true,
    "metric": 0.8542
  }
]
```

The `enabled: true` configuration is automatically used by `run_agent()` when `use_active_config=True` (default).

## Best Practices

1. **Use TaskAgent/ChatAgent**: Prefer specialized classes over `AgentMetadata`
2. **Define result_type**: Always define structured output types for task agents
3. **Use active configs**: Always use optimized prompts in production
4. **Custom metrics**: Define domain-specific metrics for better optimization
5. **Context-aware metrics**: Use context data for cost and latency optimization
6. **Error handling**: Always check `result.get('success')` after optimization

## Examples

See the [Development Process](Development_Process.md) guide for complete examples of building agents from scratch.

