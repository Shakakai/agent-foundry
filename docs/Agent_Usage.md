# Agent Usage Guide

Complete guide to running agents in production mode with optimized prompts.

## Overview

This guide covers:
- Running agents with optimized prompts
- Production deployment patterns
- Error handling and monitoring
- Performance optimization

## Running Agents in Production

### Basic Usage

```python
from agent_foundry import TaskAgent, run_agent

# Agent automatically uses optimized prompt from JSON
result = await run_agent(
    agent,
    query="What is 15 + 7?",
    use_active_config=True  # Default: uses optimized prompt
)

print(result.data.answer)  # Access structured output
print(result.output)  # Access plain text output
```

### Using Optimized Prompts

By default, `run_agent()` uses the enabled configuration from the JSON file:

```python
# Automatically uses optimized prompt
result = await run_agent(agent, "Your query here")
```

The system:
1. Loads the configuration file: `{AGENT_PROMPTS_DIR}/{agent_name}.json`
2. Finds the configuration with `"enabled": true`
3. Uses that configuration's model and system_prompt

### Explicit Configuration

Use a specific configuration:

```python
# Get specific configuration
config = agent.get_active_config()
if config:
    result = await run_agent(agent, "Your query", config=config)
```

## Task Agents

### Simple Query

```python
from agent_foundry import TaskAgent, run_agent

result = await run_agent(
    task_agent,
    query="What is 15 + 7?"
)

# Access structured output
print(result.data.answer)  # 22
print(result.data.explanation)  # "Added 15 and 7 to get 22"
```

### With Structured Context

```python
from pydantic import BaseModel

class UserContext(BaseModel):
    user_id: str
    preferences: dict

# Pass structured context
context = UserContext(user_id="123", preferences={"theme": "dark"})
result = await run_agent(
    task_agent,
    query="Recommend a product",
    context=context
)
```

### Error Handling

```python
import asyncio
from agent_foundry import run_agent

async def safe_run_agent(agent, query):
    try:
        result = await run_agent(agent, query)
        return result
    except Exception as e:
        print(f"Error running agent: {e}")
        # Fallback logic
        return None

result = await safe_run_agent(agent, "Your query")
```

## Chat Agents

### Single Turn

```python
from agent_foundry import ChatAgent, run_agent

result = await run_agent(
    chat_agent,
    query="I need help with my password"
)

print(result.output)  # Agent's response
```

### Multi-Turn Conversation

```python
# First turn
result1 = await run_agent(chat_agent, "Hello!")
history = result1.all_messages()

# Second turn - continue conversation
result2 = await run_agent(
    chat_agent,
    "Tell me more",
    message_history=history
)

# Third turn
result3 = await run_agent(
    chat_agent,
    "Thanks!",
    message_history=result2.all_messages()
)
```

### Managing Conversation History

```python
# Initialize empty history
history = []

# Each turn
result = await run_agent(chat_agent, user_message, message_history=history)
history = result.all_messages()  # Update history for next turn
```

## Production Patterns

### Async/Await Pattern

```python
import asyncio
from agent_foundry import run_agent

async def process_requests(queries):
    results = []
    for query in queries:
        result = await run_agent(agent, query)
        results.append(result)
    return results

# Run multiple queries
queries = ["Query 1", "Query 2", "Query 3"]
results = await process_requests(queries)
```

### Concurrent Processing

```python
import asyncio
from agent_foundry import run_agent

async def process_concurrent(queries):
    tasks = [run_agent(agent, query) for query in queries]
    results = await asyncio.gather(*tasks)
    return results

# Process multiple queries concurrently
queries = ["Query 1", "Query 2", "Query 3"]
results = await process_concurrent(queries)
```

### Retry Logic

```python
import asyncio
from agent_foundry import run_agent

async def run_with_retry(agent, query, max_retries=3):
    for attempt in range(max_retries):
        try:
            result = await run_agent(agent, query)
            return result
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)  # Exponential backoff
    return None

result = await run_with_retry(agent, "Your query")
```

### Timeout Handling

```python
import asyncio
from agent_foundry import run_agent

async def run_with_timeout(agent, query, timeout=30):
    try:
        result = await asyncio.wait_for(
            run_agent(agent, query),
            timeout=timeout
        )
        return result
    except asyncio.TimeoutError:
        print(f"Request timed out after {timeout} seconds")
        return None

result = await run_with_timeout(agent, "Your query", timeout=30)
```

## Web Application Integration

### FastAPI Example

```python
from fastapi import FastAPI, HTTPException
from agent_foundry import run_agent
import agent_foundry  # Load .env

app = FastAPI()

@app.post("/api/agent/query")
async def query_agent(request: dict):
    try:
        query = request.get("query")
        agent_name = request.get("agent_name", "basic_agent")
        
        # Discover agents
        from agent_foundry import discover_agents
        agents = discover_agents()
        
        if agent_name not in agents:
            raise HTTPException(status_code=404, detail="Agent not found")
        
        agent = agents[agent_name]
        result = await run_agent(agent, query)
        
        return {
            "output": result.output,
            "data": result.data.dict() if hasattr(result.data, 'dict') else result.data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
```

### Flask Example

```python
from flask import Flask, request, jsonify
from agent_foundry import run_agent, discover_agents
import asyncio
import agent_foundry  # Load .env

app = Flask(__name__)

@app.route("/api/agent/query", methods=["POST"])
def query_agent():
    data = request.json
    query = data.get("query")
    agent_name = data.get("agent_name", "basic_agent")
    
    try:
        agents = discover_agents()
        if agent_name not in agents:
            return jsonify({"error": "Agent not found"}), 404
        
        agent = agents[agent_name]
        result = asyncio.run(run_agent(agent, query))
        
        return jsonify({
            "output": result.output,
            "data": result.data.dict() if hasattr(result.data, 'dict') else result.data
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
```

## Monitoring and Logging

### Basic Logging

```python
import logging
from agent_foundry import run_agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def monitored_run(agent, query):
    logger.info(f"Running agent {agent.agent_name} with query: {query}")
    try:
        result = await run_agent(agent, query)
        logger.info(f"Agent completed successfully")
        return result
    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise

result = await monitored_run(agent, "Your query")
```

### Telemetry Integration

```python
from agent_foundry import configure_telemetry

# Configure telemetry (set AGENT_TELEMETRY_PROVIDER=logfire in .env)
telemetry = configure_telemetry(provider="logfire")
telemetry.instrument_pydantic_ai()

# Now all agent runs are automatically instrumented
result = await run_agent(agent, "Your query")
```

### Performance Monitoring

```python
import time
from agent_foundry import run_agent

async def monitored_run(agent, query):
    start_time = time.time()
    try:
        result = await run_agent(agent, query)
        duration = time.time() - start_time
        
        # Log performance metrics
        print(f"Query: {query}")
        print(f"Duration: {duration:.2f}s")
        print(f"Output length: {len(result.output)}")
        
        return result
    except Exception as e:
        duration = time.time() - start_time
        print(f"Error after {duration:.2f}s: {e}")
        raise

result = await monitored_run(agent, "Your query")
```

## Error Handling

### Common Errors

#### Agent Not Found

```python
from agent_foundry import discover_agents

try:
    agents = discover_agents()
    if agent_name not in agents:
        raise ValueError(f"Agent '{agent_name}' not found")
except ValueError as e:
    print(f"Error: {e}")
    # Handle error
```

#### Configuration Not Found

```python
config = agent.get_active_config()
if not config:
    # Use default configuration
    result = await run_agent(agent, query, use_active_config=False)
else:
    result = await run_agent(agent, query, use_active_config=True)
```

#### API Errors

```python
from openai import APIError

try:
    result = await run_agent(agent, query)
except APIError as e:
    if e.status_code == 429:  # Rate limit
        print("Rate limit exceeded, retrying...")
        await asyncio.sleep(60)
        result = await run_agent(agent, query)
    else:
        raise
```

## Performance Optimization

### Caching

```python
from functools import lru_cache
import hashlib

cache = {}

async def cached_run(agent, query):
    # Create cache key
    cache_key = hashlib.md5(f"{agent.agent_name}:{query}".encode()).hexdigest()
    
    # Check cache
    if cache_key in cache:
        return cache[cache_key]
    
    # Run agent
    result = await run_agent(agent, query)
    
    # Cache result
    cache[cache_key] = result
    
    return result
```

### Batch Processing

```python
async def batch_process(agent, queries, batch_size=10):
    results = []
    for i in range(0, len(queries), batch_size):
        batch = queries[i:i+batch_size]
        batch_results = await asyncio.gather(*[
            run_agent(agent, query) for query in batch
        ])
        results.extend(batch_results)
    return results
```

## Best Practices

1. **Always Use Active Config**: Let the system use optimized prompts automatically
2. **Handle Errors Gracefully**: Implement proper error handling and fallbacks
3. **Monitor Performance**: Track latency, costs, and success rates
4. **Use Async Properly**: Leverage async/await for concurrent processing
5. **Implement Retries**: Add retry logic for transient failures
6. **Log Everything**: Log queries, responses, and errors for debugging
7. **Set Timeouts**: Prevent hanging requests with timeouts
8. **Cache When Appropriate**: Cache frequent queries to reduce costs

## Next Steps

- Read [API Reference](API.md) for detailed API documentation
- See [Development Process](Development_Process.md) for agent creation workflow
- Check [Optimization Guide](Optimization.md) for prompt optimization

