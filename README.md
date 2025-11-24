# AgentFoundry

> A professional framework for building and optimizing AI agents with Pydantic AI and DSPy

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-29%20passed-success.svg)]()

## Overview

AgentFoundry is a production-ready Python library that provides a unified, type-safe architecture for creating AI agents that can be iteratively improved through genetic algorithm-based prompt optimization. Built on top of [Pydantic AI](https://ai.pydantic.dev/) and [DSPy](https://dspy-docs.vercel.app/), it offers:

- **🔧 Unified Configuration**: Single `AgentMetadata` class defines your entire agent
- **🎯 Type-Safe Development**: Full Pydantic integration with structured inputs/outputs
- **🚀 Automatic Optimization**: DSPy GEPA genetic algorithm for prompt improvement
- **🔀 Multi-Model Support**: Optimize and compare across multiple LLMs simultaneously
- **🛠️ Tool-Aware**: Optimization understands and leverages agent tools
- **📊 Built-in Evaluation**: Comprehensive metrics and testing framework
- **💾 Version Control**: Track all prompt versions with performance metrics

## Installation

```bash
# Using pip
pip install agent-foundry

# Using uv (recommended for development)
uv pip install agent-foundry

# From source
git clone https://github.com/agent-foundry/agent-foundry.git
cd agent-foundry
pip install -e .
```

## Quick Start

### 1. Define Your Agent

```python
from pydantic import BaseModel, Field
from agent_foundry import AgentMetadata

# Define structured input/output types
class MathQuery(BaseModel):
    query: str = Field(description="The mathematical problem to solve")

class MathResult(BaseModel):
    answer: float = Field(description="The numerical answer")
    explanation: str = Field(description="Step-by-step explanation")

# Define tools your agent can use
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

# Create agent metadata
math_agent = AgentMetadata(
    agent_name="math_solver",
    system_prompt="You are a helpful math assistant. Use tools to solve problems.",
    default_model="openai:gpt-4o-mini",
    models=["openai:gpt-4o", "openai:gpt-4o-mini"],
    tools=[add, multiply],
    deps_type=MathQuery,
    result_type=MathResult,
)
```

### 2. Run Your Agent

```python
from agent_foundry import run_agent

# Simple usage
result = await run_agent(math_agent, "What is 15 times 8?")
print(result.data.answer)  # 120
print(result.data.explanation)  # "I used multiply(15, 8) to get 120"
```

### 3. Evaluate Performance

```python
from agent_foundry import run_eval

# Add test examples to your agent
math_agent.test_examples = [
    {"query": "What is 5 + 3?", "expected": 8},
    {"query": "What is 10 * 4?", "expected": 40},
]

# Evaluate
metrics = await run_eval(math_agent)
print(f"Average Score: {metrics['average_score']:.2f}")
```

### 4. Optimize Prompts

```python
from agent_foundry import run_optimize

# Add training data
math_agent.training_examples = [
    {"query": "Calculate 12 + 7", "expected": 19},
    {"query": "What is 6 * 9?", "expected": 54},
    # ... more examples
]

# Optimize across all models
results = await run_optimize(math_agent, auto_mode="light")
print(f"Optimization complete! Best model: {results['math_solver']['model']}")
```

## Features

### Structured I/O with Pydantic

Define type-safe interfaces using Pydantic models:

```python
class CustomerQuery(BaseModel):
    message: str
    priority: Literal["low", "medium", "high"]

class SupportResponse(BaseModel):
    response: str
    follow_up_needed: bool
    suggested_actions: list[str]

agent = AgentMetadata(
    agent_name="support_agent",
    deps_type=CustomerQuery,
    result_type=SupportResponse,
    # ...
)
```

### Tool-Aware Optimization

AgentFoundry optimizes prompts with full knowledge of your agent's tools:

```python
def search_database(query: str) -> list[dict]:
    """Search the customer database."""
    # ...

def create_ticket(title: str, description: str) -> str:
    """Create a support ticket."""
    # ...

agent = AgentMetadata(
    agent_name="support_agent",
    tools=[search_database, create_ticket],
    # ... optimization will learn when to use each tool
)
```

### Multi-Model Optimization

Optimize across multiple models and automatically select the best:

```python
agent = AgentMetadata(
    agent_name="analyzer",
    models=[
        "openai:gpt-4o",
        "openai:gpt-4o-mini",
        "openai:gpt-5",
    ],
    # ... AgentFoundry tests all models and picks the winner
)
```

### Custom Metrics

Define domain-specific evaluation metrics:

```python
def code_quality_metric(result_data, input_data=None, expected=None, **kwargs):
    score = 0.0

    # Check for bugs found
    if result_data.issues and len(result_data.issues) > 0:
        score += 0.4

    # Check for suggestions
    if result_data.suggestions and len(result_data.suggestions) >= 2:
        score += 0.3

    # Check quality score
    if 1 <= result_data.quality_score <= 10:
        score += 0.3

    return score

agent = AgentMetadata(
    agent_name="code_reviewer",
    optimization_metric=code_quality_metric,
    # ...
)
```

## Examples

The library includes diverse example agents demonstrating different use cases:

### Basic Math Agent
```bash
python -m examples.agents.basic
```
Demonstrates tool usage, structured I/O, and basic optimization.

### Data Analysis Agent
```python
from examples.agents import data_analyst_agent
from agent_foundry import run_agent

result = await run_agent(
    data_analyst_agent,
    "Analyze the trend of declining user engagement over the past 6 months"
)
print(result.data.insights)
print(result.data.recommendations)
```

### Code Review Agent
```python
from examples.agents import code_reviewer_agent

code = '''
def calculate_average(numbers):
    sum = 0
    for num in numbers:
        sum += num
    return sum / len(numbers)
'''

result = await run_agent(code_reviewer_agent, f"Review this code:\n{code}")
print(result.data.issues)
print(result.data.quality_score)
```

### Customer Support Agent
```python
from examples.agents import customer_support_agent

result = await run_agent(
    customer_support_agent,
    "I've been trying to reset my password for 3 days!"
)
print(result.data.response)
print(result.data.suggested_actions)
```

## Project Structure

```
agent-foundry/
├── agent_foundry/          # Core library code
│   ├── __init__.py         # Main API exports
│   ├── agent_metadata.py   # Agent configuration
│   ├── agent_runner.py     # Core functions (run, eval, optimize)
│   ├── optimize_agents.py  # DSPy optimization implementation
│   ├── metrics.py          # Evaluation metrics
│   └── ...
├── examples/               # Example agents
│   ├── agents/
│   │   ├── basic.py        # Math agent with tools
│   │   ├── data_analyst.py # Data analysis agent
│   │   ├── code_reviewer.py # Code review agent
│   │   └── customer_support.py # Support agent
│   └── datasets/           # Example datasets
├── tests/                  # Test suite
└── docs/                   # Documentation
```

## Configuration

AgentFoundry uses environment variables for configuration:

```bash
# Required
export OPENAI_API_KEY="your-api-key"

# Optional
export AGENT_DATASETS_DIR="./datasets"  # Dataset location
export AGENT_PROMPTS_DIR="./prompts"    # Saved prompts location
export AGENT_MODULES="examples.agents"   # Agent discovery
```

Or use a `.env` file:

```env
OPENAI_API_KEY=your-api-key
AGENT_DATASETS_DIR=./examples/datasets
AGENT_PROMPTS_DIR=./examples/prompts
AGENT_MODULES=examples.agents
```

## CLI Usage

AgentFoundry includes a powerful CLI:

```bash
# Run an agent
python cli.py run "What is 2 + 2?" basic_agent

# Evaluate performance
python cli.py eval basic_agent

# Optimize prompts
python cli.py optimize basic_agent --mode light

# Interactive mode
python run_agent_cli.py basic_agent
```

## Development

### Setup

```bash
# Clone repository
git clone https://github.com/agent-foundry/agent-foundry.git
cd agent-foundry

# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=agent_foundry --cov-report=html
```

### Running Examples

```bash
# Environment variables are loaded from .env file automatically
# Make sure your .env file contains:
#   AGENT_MODULES=examples.agents
#   AGENT_DATASETS_DIR=/path/to/examples/datasets
#   AGENT_PROMPTS_DIR=/path/to/examples/prompts
#   OPENAI_API_KEY=your_key_here

# Run demo
python main.py

# Run specific example
python -m examples.agents.basic
```

## Advanced Topics

### Dataset Management

Datasets are JSON files with training, validation, and test examples:

```json
{
  "training": [
    {"query": "Example 1", "expected": "Answer 1"},
    {"query": "Example 2", "expected": "Answer 2"}
  ],
  "validation": [
    {"query": "Val 1", "expected": "Answer"}
  ],
  "test": [
    {"query": "Test 1", "keywords": ["key1", "key2"]}
  ]
}
```

### Optimization Modes

- **light**: 5 iterations, quick testing
- **medium**: 10 iterations, balanced (default)
- **heavy**: 20 iterations, thorough

```bash
python cli.py optimize --mode heavy
```

### Version Control

All optimized prompts are saved with metrics:

```bash
# View all configurations
python -m agent_foundry.prompt_manager summary

# Enable specific configuration
python -m agent_foundry.prompt_manager enable basic_agent 2

# Compare configurations
python -m agent_foundry.prompt_manager compare basic_agent 1 2
```

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass (`pytest tests/`)
5. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) for details.

## Citation

If you use AgentFoundry in your research, please cite:

```bibtex
@software{agentfoundry2024,
  title = {AgentFoundry: A Framework for Building and Optimizing AI Agents},
  author = {AgentFoundry Contributors},
  year = {2024},
  url = {https://github.com/agent-foundry/agent-foundry}
}
```

## Acknowledgments

Built with:
- [Pydantic AI](https://ai.pydantic.dev/) - Type-safe AI agent framework
- [DSPy](https://dspy-docs.vercel.app/) - Programming foundation models
- [Logfire](https://pydantic.dev/logfire) - Observability platform

## Links

- 📖 [Documentation](https://github.com/agent-foundry/agent-foundry#readme)
- 🐛 [Issue Tracker](https://github.com/agent-foundry/agent-foundry/issues)
- 💬 [Discussions](https://github.com/agent-foundry/agent-foundry/discussions)
- 📦 [PyPI Package](https://pypi.org/project/agent-foundry/)
