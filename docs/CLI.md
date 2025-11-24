# CLI Guide

Complete guide to using AgentFoundry's command-line interface.

## Overview

AgentFoundry provides two CLI tools:
1. **`cli.py`** - Simple command-line interface for running, evaluating, and optimizing agents
2. **`run_agent_cli.py`** - Interactive CLI for running agents with rich output

## Prerequisites

Before using the CLI, ensure:
1. Environment variables are set in your `.env` file:
   ```bash
   AGENT_MODULES=examples.agents
   AGENT_DATASETS_DIR=/path/to/datasets
   AGENT_PROMPTS_DIR=/path/to/prompts
   OPENAI_API_KEY=your-key-here
   ```
2. Agents are discoverable from the modules specified in `AGENT_MODULES`

## cli.py - Simple CLI

### Usage

```bash
python cli.py <command> [options]
```

### Commands

#### run - Execute an Agent

Run an agent with a query:

```bash
python cli.py run "What is machine learning?" [agent_name]
```

**Examples:**
```bash
# Run with default agent (basic_agent)
python cli.py run "What is 15 + 7?"

# Run with specific agent
python cli.py run "Analyze this code" code_reviewer_agent

# Run with query containing spaces (use quotes)
python cli.py run "What is the capital of France?"
```

**Output:**
```
22

```

#### eval - Evaluate Agent Performance

Evaluate an agent's performance on test examples:

```bash
python cli.py eval [agent_name]
```

**Examples:**
```bash
# Evaluate default agent
python cli.py eval

# Evaluate specific agent
python cli.py eval basic_agent
```

**Output:**
```
Running evaluation on 10 test examples...
✓ Query: What is 5 + 3?
  Response: 8
  Score: 0.950

✓ Query: What is 10 * 4?
  Response: 40
  Score: 0.920

...

Average Score: 0.875
Min Score: 0.650
Max Score: 0.980
Tests Run: 10
```

#### optimize - Optimize Agent Prompts

Optimize agent prompts using DSPy GEPA:

```bash
python cli.py optimize [agent_name] [--mode light|medium|heavy] [--iterations N]
```

**Options:**
- `--mode`: Optimization mode (`light`, `medium`, `heavy`)
  - `light`: 2 iterations, ~2-5 minutes
  - `medium`: 10 iterations, ~30 minutes (default)
  - `heavy`: 20 iterations, ~1-2 hours
- `--iterations`: Override mode with specific number of iterations

**Examples:**
```bash
# Optimize with default settings (medium mode)
python cli.py optimize

# Optimize specific agent
python cli.py optimize basic_agent

# Quick test with light mode
python cli.py optimize --mode light

# Custom iterations
python cli.py optimize --iterations 5

# Combine options
python cli.py optimize basic_agent --mode heavy
```

**Output:**
```
Starting optimization for basic_agent...
Using model: openai:gpt-4o
Training examples: 20
Validation examples: 5

Running GEPA optimization...
Generation 1/10: Best score: 0.750
Generation 2/10: Best score: 0.820
...

Optimization complete!
✓ basic_agent: 0.8542
  Model: openai:gpt-4o
  Saved to: /path/to/prompts/basic_agent.json
```

#### help - Show Help

```bash
python cli.py help
# or
python cli.py --help
# or
python cli.py -h
```

## run_agent_cli.py - Interactive CLI

### Usage

```bash
python run_agent_cli.py <agent_name>
```

### Features

- **Agent Information Display**: Shows agent configuration, tools, and capabilities
- **Interactive Input**: Prompts for query and optional context
- **Rich Output**: Formatted results with tool usage information
- **Chat Mode**: Automatic chat session for chat agents

### Examples

#### Task Agent

```bash
python run_agent_cli.py basic_agent
```

**Output:**
```
======================================================================
Agent: basic_agent
======================================================================

🤖 Type: Task Agent

📝 Description:
  You are a helpful math assistant that uses tools to solve mathematical problems...

🔧 Configuration:
  • Active model: openai:gpt-4o-mini
  • Available models: openai:gpt-4o, openai:gpt-4o-mini
  • Temperature: 0.7

🛠️  Available Tools (5):
  • add: Add two numbers
  • subtract: Subtract b from a
  • multiply: Multiply two numbers
  • divide: Divide a by b
  • power: Raise base to the power of exponent

📊 Dataset Information:
  • Training examples: 20
  • Validation examples: 5
  • Test examples: 10

──────────────────────────────────────────────────────────────────────
Input
──────────────────────────────────────────────────────────────────────

What would you like the agent to do?
📝 Your query
──────────────────────────────────────────────────────────────────────
What is 15 * 7?
[Ctrl+D to finish]

──────────────────────────────────────────────────────────────────────
Running Agent...
──────────────────────────────────────────────────────────────────────
⏳ Processing your request...

──────────────────────────────────────────────────────────────────────
Result
======================================================================

105

The calculation is 15 multiplied by 7, which equals 105.

──────────────────────────────────────────────────────────────────────
Complete ✓
======================================================================
```

#### Chat Agent

For chat agents, the CLI automatically enters interactive chat mode:

```bash
python run_agent_cli.py basic_chat_agent
```

**Output:**
```
======================================================================
Agent: basic_chat_agent
======================================================================

🤖 Type: Chat Agent
...

💡 This is a chat agent - starting interactive chat session...

======================================================================
💬 Interactive Chat Session
======================================================================
Starting chat session...
Commands:
  • Type your message and press Enter to send
  • Press Shift+Enter for newline (multiline messages)
  • Type 'exit' or 'quit' to end session
  • Press Ctrl+C to interrupt

You: Hello!
🤔 Thinking...

Agent: Hello! How can I help you today?

You: I need help with math
🤔 Thinking...

Agent: I'd be happy to help you with math! What would you like to know?

You: exit

👋 Ending chat session. Goodbye!

Chat session ended after 2 turn(s).
```

### Interactive Input

#### Single-line Input

Simply type your query and press Enter.

#### Multi-line Input

For multi-line queries:
- **Unix/Mac**: Press `Ctrl+D` to finish input
- **Windows**: Press `Ctrl+Z` then Enter

Example:
```
📝 Your query
──────────────────────────────────────────────────────────────────────
Please analyze the following code:

def calculate_average(numbers):
    sum = 0
    for num in numbers:
        sum += num
    return sum / len(numbers)

What improvements would you suggest?
[Ctrl+D]
```

### Error Handling

#### Missing Environment Variables

```
❌ Missing required environment variables:
  • AGENT_MODULES
  • AGENT_DATASETS_DIR
  • AGENT_PROMPTS_DIR

Please set these in your .env file in the project root.
```

**Solution:** Ensure your `.env` file contains all required variables.

#### Agent Not Found

```
❌ Error: Agent 'unknown_agent' not found.

Available agents: basic_agent, code_reviewer_agent
```

**Solution:** Check the agent name and ensure it's discoverable from `AGENT_MODULES`.

#### Empty Query

```
❌ Error: Query cannot be empty.
```

**Solution:** Provide a non-empty query.

## Makefile Commands

The Makefile provides convenient shortcuts:

### Running Agents

```bash
# Run demo application
make run

# Interactive agent runner
make run-agent AGENT=basic_agent

# Run agent with query
make agent-run QUERY="What is 15 + 7?"
```

### Evaluation

```bash
# Evaluate agent
make agent-eval [AGENT=basic_agent]
```

### Optimization

```bash
# Optimize all agents (medium mode)
make optimize

# Quick test (light mode)
make optimize-light

# Thorough optimization (heavy mode)
make optimize-heavy

# Optimize specific agent
make optimize-agent AGENT=basic_agent MODE=light
```

### Configuration Management

```bash
# View all configurations
make prompt-summary

# Enable a configuration
make prompt-enable AGENT=basic_agent INDEX=2

# Compare configurations
make prompt-compare AGENT=basic_agent INDEX1=1 INDEX2=2
```

### Testing

```bash
# Run test suite
make test

# Test metrics
make test-metrics
```

## Environment Variables

The CLI automatically loads environment variables from `.env` file. Required variables:

- `AGENT_MODULES`: Comma-separated module paths (e.g., `examples.agents`)
- `AGENT_DATASETS_DIR`: Path to datasets directory
- `AGENT_PROMPTS_DIR`: Path to prompts directory
- `OPENAI_API_KEY`: Your OpenAI API key

## Tips and Best Practices

1. **Use quotes for queries with spaces**: Always quote queries containing spaces
2. **Check agent discovery**: Run `python cli.py eval` to verify agents are discoverable
3. **Start with light mode**: Use `--mode light` for quick testing
4. **Review optimization results**: Check the JSON files after optimization
5. **Use interactive CLI for exploration**: `run_agent_cli.py` is great for testing agents interactively

## Troubleshooting

### "ModuleNotFoundError: No module named 'agent_foundry'"

**Solution:** Ensure AgentFoundry is in your Python path. See [Installation Guide](Installation.md).

### "ValueError: AGENT_MODULES environment variable is required"

**Solution:** Set `AGENT_MODULES` in your `.env` file.

### "Agent not found" errors

**Solution:** 
1. Verify the agent name is correct (case-sensitive)
2. Check that `AGENT_MODULES` includes the module containing your agent
3. Ensure the agent is defined as a module-level constant

### Optimization takes too long

**Solution:**
- Use `--mode light` for faster iterations
- Reduce the number of training examples
- Optimize one agent at a time

## Next Steps

- Read the [API Guide](API.md) for programmatic usage
- Follow the [Development Process](Development_Process.md) to create your own agents
- See [Optimization Guide](Optimization.md) for detailed optimization strategies

