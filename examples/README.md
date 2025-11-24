# Examples Module

This module contains example agents, datasets, and configurations to demonstrate the Epistemix AI Template library functionality.

## Directory Structure

```
examples/
├── __init__.py
├── agents/               # Example agents
│   ├── __init__.py
│   ├── basic.py         # Basic math agent
│   └── tools.py         # Math tools for the agent
├── datasets/            # Training/validation/test datasets
│   └── basic_agent.json
└── prompts/             # Optimized prompts (generated)
    └── basic_agent.json
```

## Basic Math Agent

The `basic_agent` demonstrates:
- Using tools (add, subtract, multiply, divide, power)
- Auto-loading datasets from JSON
- Multi-model optimization
- Environment variable configuration

## Required Environment Variables

To use the examples, create a `.env` file in the project root with these variables:

```bash
# Required: Module(s) containing agents
AGENT_MODULES=examples.agents

# Required: Directory for datasets (use absolute path)
AGENT_DATASETS_DIR=/path/to/project/examples/datasets

# Required: Directory for optimized prompts (use absolute path)
AGENT_PROMPTS_DIR=/path/to/project/examples/prompts

# Required: OpenAI API key
OPENAI_API_KEY=your_key_here
```

The `.env` file is automatically loaded when you import `agent_foundry` or run any of the CLI commands. No need to source any scripts!

## Usage Examples

### 1. Run the Agent

```python
import asyncio
from examples.agents import basic_agent
from optimize.agent_runner import run_agent

async def main():
    result = await run_agent(basic_agent, "What is 5 + 3?")
    print(result.output)

asyncio.run(main())
```

### 2. Evaluate Performance

```python
import asyncio
from examples.agents import basic_agent
from optimize.agent_runner import run_eval

async def main():
    metrics = await run_eval(basic_agent)
    print(f"Score: {metrics['average_score']:.3f}")

asyncio.run(main())
```

### 3. Optimize the Agent

```python
import asyncio
from examples.agents import basic_agent
from optimize.agent_runner import run_optimize

async def main():
    results = await run_optimize(basic_agent, auto_mode="light")
    print(f"Success: {results['basic_agent']['success']}")

asyncio.run(main())
```

Or use the Makefile (make sure your .env file is set up):

```bash
# Light optimization (2 iterations, ~2-5 mins)
make optimize-light

# Medium optimization (~30 mins)
make optimize-medium

# Heavy optimization (~1-2 hours)
make optimize-heavy
```

## Creating Your Own Agent

1. **Create your agent module** (e.g., `myproject/agents/`)
2. **Define your agent** using `AgentMetadata`
3. **Create datasets** in JSON format
4. **Set environment variables** to point to your modules/directories
5. **Run optimization and evaluation**

Example agent structure for your project:

```
myproject/
├── agents/
│   ├── __init__.py
│   └── my_agent.py
├── datasets/
│   └── my_agent.json
└── prompts/
    └── my_agent.json
```

Set environment variables in your `.env` file:
```bash
AGENT_MODULES=myproject.agents
AGENT_DATASETS_DIR=/path/to/myproject/datasets
AGENT_PROMPTS_DIR=/path/to/myproject/prompts
```

## Notes

- The examples module is designed to be self-contained
- You can copy this structure to create your own agent projects
- All paths should be absolute when setting environment variables
- The library discovers agents automatically from AGENT_MODULES

