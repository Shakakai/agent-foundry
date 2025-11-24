# Installation Guide

This guide explains how to install and set up AgentFoundry in your project. **Note: AgentFoundry is not a pip package and must be referenced via file paths.**

## Prerequisites

- Python 3.12 or higher
- pip or uv package manager
- Git (to clone the repository)

## Installation Methods

### Method 1: Clone Repository and Reference Directly

1. **Clone the repository:**
   ```bash
   git clone https://github.com/agent-foundry/agent-foundry.git
   cd agent-foundry
   ```

2. **Install dependencies:**
   ```bash
   # Using pip
   pip install -r requirements.txt
   
   # Or using uv (recommended)
   uv pip install -r requirements.txt
   ```

3. **Reference in your project:**
   
   Add the AgentFoundry directory to your Python path. You can do this in several ways:

   **Option A: Add to PYTHONPATH environment variable**
   ```bash
   export PYTHONPATH="${PYTHONPATH}:/path/to/agent-foundry"
   ```

   **Option B: Add to sys.path in your code**
   ```python
   import sys
   from pathlib import Path
   
   # Add agent-foundry to path
   agent_foundry_path = Path("/path/to/agent-foundry")
   if str(agent_foundry_path) not in sys.path:
       sys.path.insert(0, str(agent_foundry_path))
   
   # Now you can import
   from agent_foundry import TaskAgent, run_agent
   ```

   **Option C: Use relative imports (if in same parent directory)**
   ```python
   import sys
   from pathlib import Path
   
   # Get parent directory containing both projects
   parent_dir = Path(__file__).parent.parent
   agent_foundry_path = parent_dir / "agent-foundry"
   
   if str(agent_foundry_path) not in sys.path:
       sys.path.insert(0, str(agent_foundry_path))
   ```

### Method 2: Install as Editable Package (Development)

If you want to modify AgentFoundry or develop alongside it:

```bash
# Clone the repository
git clone https://github.com/agent-foundry/agent-foundry.git
cd agent-foundry

# Install in editable mode
pip install -e .

# Or with uv
uv pip install -e .
```

This allows you to import AgentFoundry from anywhere, and changes to the code will be immediately available.

### Method 3: Copy to Your Project

You can copy the `agent_foundry` directory directly into your project:

```bash
# Copy the agent_foundry module
cp -r /path/to/agent-foundry/agent_foundry /path/to/your/project/

# Install dependencies in your project
cd /path/to/your/project
pip install dspy pydantic-ai-slim[openai] python-dotenv logfire prompt-toolkit
```

Then import normally:
```python
from agent_foundry import TaskAgent, run_agent
```

## Required Dependencies

AgentFoundry requires the following packages:

- `dspy>=3.0.4` - DSPy framework for optimization
- `pydantic-ai-slim[openai]>=1.16.0` - Pydantic AI for agent execution
- `python-dotenv>=1.0.0` - Environment variable management
- `logfire>=4.14.2` - Observability (optional)
- `prompt-toolkit>=3.0.0` - Enhanced CLI (optional)

Install all dependencies:
```bash
pip install dspy pydantic-ai-slim[openai] python-dotenv logfire prompt-toolkit
```

## Environment Setup

1. **Create a `.env` file in your project root:**
   ```bash
   # .env
   OPENAI_API_KEY=your-api-key-here
   AGENT_MODULES=your_module.agents
   AGENT_DATASETS_DIR=/path/to/your/datasets
   AGENT_PROMPTS_DIR=/path/to/your/prompts
   ```

2. **Required Environment Variables:**
   - `OPENAI_API_KEY`: Your OpenAI API key (required for OpenAI models)
   - `AGENT_MODULES`: Comma-separated list of Python module paths containing your agents
   - `AGENT_DATASETS_DIR`: Directory containing agent dataset JSON files
   - `AGENT_PROMPTS_DIR`: Directory where optimized prompts will be stored

3. **Optional Environment Variables:**
   - `AGENT_TELEMETRY_PROVIDER`: Set to "logfire" to enable telemetry, "console" for logging, or "disabled" (default)

## Verify Installation

Test that AgentFoundry is properly installed:

```python
# test_installation.py
import sys
from pathlib import Path

# Add agent-foundry to path (adjust path as needed)
agent_foundry_path = Path("/path/to/agent-foundry")
if str(agent_foundry_path) not in sys.path:
    sys.path.insert(0, str(agent_foundry_path))

try:
    from agent_foundry import TaskAgent, run_agent, __version__
    print(f"✓ AgentFoundry {__version__} imported successfully")
    print("✓ Installation verified!")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    print("Make sure agent-foundry is in your Python path")
```

## Project Structure

After installation, your project structure should look like:

```
your-project/
├── .env                          # Environment variables
├── your_agents/
│   ├── __init__.py
│   └── my_agent.py              # Your agent definitions
├── datasets/
│   └── my_agent.json            # Agent datasets
├── prompts/
│   └── my_agent.json            # Optimized prompts (generated)
└── main.py                      # Your application code
```

## Troubleshooting

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'agent_foundry'`

**Solutions:**
1. Verify the path is correct in your `sys.path` modification
2. Check that you're using absolute paths, not relative paths
3. Ensure the `agent_foundry` directory exists at the specified path
4. Try using `Path(__file__).parent` to get absolute paths relative to your script

### Missing Dependencies

**Problem:** Import errors for `dspy`, `pydantic_ai`, etc.

**Solution:**
```bash
pip install dspy pydantic-ai-slim[openai] python-dotenv
```

### Environment Variables Not Loading

**Problem:** `ValueError: AGENT_MODULES environment variable is required`

**Solution:**
1. Ensure `.env` file exists in your project root
2. Verify `.env` file has correct variable names (no spaces around `=`)
3. Make sure `python-dotenv` is installed
4. Import `agent_foundry` early in your code to trigger `.env` loading:
   ```python
   import agent_foundry  # This loads .env automatically
   ```

### Path Issues on Windows

On Windows, use forward slashes or raw strings:
```python
agent_foundry_path = Path(r"C:\path\to\agent-foundry")
# Or
agent_foundry_path = Path("C:/path/to/agent-foundry")
```

## Next Steps

After installation:

1. Read the [API Guide](API.md) to understand the core API
2. Follow the [Development Process](Development_Process.md) to create your first agent
3. Check out the [CLI Guide](CLI.md) for command-line usage

## Development Setup

For contributing to AgentFoundry or running tests:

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

