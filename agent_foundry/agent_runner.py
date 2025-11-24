"""
Main functions for running agents, evaluations, and optimizations.

This module provides the core functions for both task and chat agents:
- run_agent(): Execute an agent (automatically detects task vs chat)
- run_task_agent(): Execute a task agent with structured output
- run_chat_agent(): Execute a chat agent with message history support
- run_eval(): Evaluate agent performance on test examples
- run_optimize(): Optimize agent prompts using DSPY GEPA
"""
import asyncio
import json
from typing import Optional, List, Dict, Any, Union
from pathlib import Path

from pydantic_ai import Agent

from agent_foundry.agent_metadata import AgentMetadata, TaskAgent, ChatAgent
from agent_foundry.metrics import composite_metric
from agent_foundry.optimize_agents import optimize_agent as _dspy_optimize_agent


async def run_task_agent(
    metadata: Union[TaskAgent, AgentMetadata],
    query: str,
    context: Optional[Any] = None,
    config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Run a task agent with the given query and optional structured context.

    Task agents are designed for specific, well-defined tasks with structured outputs.
    They must have a result_type defined.

    Args:
        metadata: TaskAgent or AgentMetadata instance defining the task agent
        query: The query/prompt to send to the agent
        context: Optional structured context (deps_type instance or dict) to pass to the agent
        config: Optional specific config to use. If None, uses enabled config from JSON.

    Returns:
        The agent's response with structured output in result.data

    Example:
        ```python
        from agent_foundry import TaskAgent
        from pydantic import BaseModel
        
        class MathResult(BaseModel):
            answer: float
            
        agent = TaskAgent(
            agent_name="math_agent",
            result_type=MathResult,
            models=["openai:gpt-4o"]
        )
        
        # Run with simple query
        result = await run_task_agent(agent, "What is 15 + 7?")
        print(result.data.answer)  # 22
        
        # Run with structured context (if deps_type is defined)
        context = {"user_id": "123", "preferences": {...}}
        result = await run_task_agent(agent, "Help me", context=context)
        ```
    """
    # Validate this is a task agent
    if not metadata.is_task_agent():
        raise ValueError(
            f"Agent '{metadata.agent_name}' is not a task agent. "
            f"Use run_chat_agent() for chat agents."
        )

    # Create agent from metadata
    agent_kwargs = metadata.to_pydantic_ai_kwargs(config)

    # Create the agent with type parameters
    # Task agents MUST have result_type
    # Note: In pydantic-ai, result_type and deps_type are type parameters, not constructor args
    if metadata.deps_type is not None:
        # Agent with both deps and result type
        agent = Agent[metadata.deps_type, metadata.result_type](**agent_kwargs)
    else:
        # Agent with only result type
        agent = Agent[type(None), metadata.result_type](**agent_kwargs)

    # Run the agent
    if context:
        if metadata.deps_type is not None:
            # Structured dependencies - convert dict to deps_type if needed
            if isinstance(context, dict) and not isinstance(context, metadata.deps_type):
                deps = metadata.deps_type(**context)
            else:
                deps = context
            result = await agent.run(query, deps=deps)
        else:
            # Unstructured context
            result = await agent.run(query, message_history=context) if isinstance(context, list) else await agent.run(query)
    else:
        result = await agent.run(query)

    return result


async def run_chat_agent(
    metadata: Union[ChatAgent, AgentMetadata],
    user_message: str,
    message_history: Optional[List] = None,
    config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Run a chat agent with message history support.

    Chat agents are designed for interactive conversations and maintain
    message history across turns.

    Args:
        metadata: ChatAgent or AgentMetadata instance defining the chat agent
        user_message: The user's message in this turn
        message_history: Optional list of previous messages (from result.all_messages())
        config: Optional specific config to use. If None, uses enabled config from JSON.

    Returns:
        The agent's response. Use result.all_messages() to get updated history.

    Example:
        ```python
        from agent_foundry import ChatAgent
        
        agent = ChatAgent(
            agent_name="support_agent",
            models=["openai:gpt-4o"]
        )
        
        # First turn
        result1 = await run_chat_agent(agent, "I need help with my password")
        history = result1.all_messages()

        # Second turn - continue conversation with history
        result2 = await run_chat_agent(
            agent,
            "I tried resetting but didn't get the email",
            message_history=history
        )
        print(result2.data)  # Agent's response
        ```
    """
    # Validate this is a chat agent
    if not metadata.is_chat_agent():
        raise ValueError(
            f"Agent '{metadata.agent_name}' is not a chat agent. "
            f"Use run_task_agent() for task agents."
        )

    # Create agent from metadata
    agent_kwargs = metadata.to_pydantic_ai_kwargs(config)

    # Create the agent with optional type parameters
    # Chat agents can optionally have result_type and deps_type
    # Note: In pydantic-ai, result_type and deps_type are type parameters, not constructor args
    if metadata.result_type is not None and metadata.deps_type is not None:
        # Agent with both deps and result type
        agent = Agent[metadata.deps_type, metadata.result_type](**agent_kwargs)
    elif metadata.result_type is not None:
        # Agent with only result type
        agent = Agent[type(None), metadata.result_type](**agent_kwargs)
    elif metadata.deps_type is not None:
        # Agent with only deps type
        agent = Agent[metadata.deps_type, type(None)](**agent_kwargs)
    else:
        # Plain agent with no type parameters
        agent = Agent(**agent_kwargs)

    # Run with message history
    if message_history:
        result = await agent.run(user_message, message_history=message_history)
    else:
        result = await agent.run(user_message)

    return result


async def run_agent(
    metadata: Union[TaskAgent, ChatAgent, AgentMetadata],
    query: str,
    context: Optional[Any] = None,
    message_history: Optional[List] = None,
    config: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Universal agent runner that automatically dispatches to the correct handler.

    Automatically detects whether the agent is a TaskAgent or ChatAgent and
    calls the appropriate specialized function with the correct input handling:
    - TaskAgent: Uses context (structured deps_type if defined)
    - ChatAgent: Uses message_history (list of messages)

    Args:
        metadata: TaskAgent, ChatAgent, or AgentMetadata instance
        query: The query/prompt or user message to send to the agent
        context: Optional structured context for TaskAgent (deps_type instance or dict)
        message_history: Optional message history for ChatAgent (list from result.all_messages())
        config: Optional specific config to use. If None, uses enabled config from JSON.

    Returns:
        The agent's response

    Examples:
        ```python
        from agent_foundry import TaskAgent, ChatAgent, run_agent
        from pydantic import BaseModel
        
        # TaskAgent with structured output
        class MathResult(BaseModel):
            answer: float
            explanation: str
            
        math_agent = TaskAgent(
            agent_name="math_solver",
            result_type=MathResult,
            models=["openai:gpt-4o"]
        )
        
        result = await run_agent(math_agent, "What is 15 + 7?")
        print(result.data.answer)  # 22
        print(result.data.explanation)  # Step-by-step explanation
        
        # ChatAgent with message history
        chat_agent = ChatAgent(
            agent_name="support",
            models=["openai:gpt-4o"]
        )
        
        # First turn
        result1 = await run_agent(chat_agent, "Hello!")
        
        # Continue conversation with history
        result2 = await run_agent(
            chat_agent,
            "Tell me more",
            message_history=result1.all_messages()
        )
        ```
    """
    if metadata.is_task_agent():
        # TaskAgent uses context parameter
        if message_history is not None:
            raise ValueError(
                f"TaskAgent '{metadata.agent_name}' does not accept message_history. "
                f"Use context parameter for structured input instead, or use ChatAgent for conversations."
            )
        return await run_task_agent(metadata, query, context=context, config=config)
    else:  # ChatAgent
        # ChatAgent uses message_history parameter
        if context is not None:
            raise ValueError(
                f"ChatAgent '{metadata.agent_name}' does not accept context parameter. "
                f"Use message_history parameter for conversation history instead, or use TaskAgent for structured I/O."
            )
        return await run_chat_agent(metadata, query, message_history=message_history, config=config)


async def run_eval(
    metadata: AgentMetadata,
    config: Optional[Dict[str, Any]] = None,
    use_test_examples: bool = True,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Evaluate an agent's performance on test examples.
    
    Uses the enabled configuration from the agent's JSON file to determine
    which model and system_prompt to evaluate.
    
    Args:
        metadata: AgentMetadata instance defining the agent
        config: Optional specific config to use. If None, uses enabled config from JSON.
        use_test_examples: If True, use test_examples; otherwise use validation_examples
        verbose: If True, print detailed results
        
    Returns:
        Dictionary containing evaluation metrics:
        - average_score: Mean score across all examples
        - min_score: Minimum score
        - max_score: Maximum score
        - num_tests: Number of test examples
        - results: List of individual results
        
    Example:
        ```python
        metadata = AgentMetadata(
            agent_name="basic_agent",
            models=["openai:gpt-4o", "openai:gpt-4o-mini"],
            test_examples=[
                {"query": "What is AI?", "keywords": ["artificial", "intelligence"]}
            ]
        )
        
        metrics = await run_eval(metadata)
        print(f"Average score: {metrics['average_score']:.3f}")
        ```
    """
    # Get test examples
    examples = metadata.test_examples if use_test_examples else metadata.validation_examples
    if not examples:
        raise ValueError(f"No {'test' if use_test_examples else 'validation'} examples provided for {metadata.agent_name}")
    
    # Create agent from metadata
    # to_pydantic_ai_kwargs will use optimized config from JSON if available,
    # otherwise falls back to default system_prompt and default_model
    agent_kwargs = metadata.to_pydantic_ai_kwargs(config)
    
    # Create the agent with optional type parameters
    # Note: In pydantic-ai, result_type and deps_type are type parameters, not constructor args
    if metadata.result_type is not None and metadata.deps_type is not None:
        # Agent with both deps and result type
        agent = Agent[metadata.deps_type, metadata.result_type](**agent_kwargs)
    elif metadata.result_type is not None:
        # Agent with only result type
        agent = Agent[type(None), metadata.result_type](**agent_kwargs)
    elif metadata.deps_type is not None:
        # Agent with only deps type
        agent = Agent[metadata.deps_type, type(None)](**agent_kwargs)
    else:
        # Plain agent with no type parameters
        agent = Agent(**agent_kwargs)
    
    # Determine which config is being used for verbose output
    if config is None:
        active_config = metadata.get_active_config()
        if active_config:
            config = active_config
        else:
            config = {"model": metadata.default_model, "system_prompt": "defaults"}
    
    # Evaluate on each example
    scores = []
    results = []
    
    if verbose:
        print(f"\n\nEvaluating {metadata.agent_name}")
        print(f"Model: {config['model']}")
        print(f"Running {len(examples)} test examples...\n")
    
    for i, example in enumerate(examples, 1):
        query = example.get('query', '')
        keywords = example.get('keywords')
        expected = example.get('expected')
        
        try:
            # Run the agent
            result = await agent.run(query)
            
            # Determine result data and input data for metric
            # Prefer structured data, fall back to strings
            if hasattr(result, 'data') and result.data is not None:
                # Structured output - pass directly to metric
                result_data = result.data
                response_str = str(result.data)  # For display/logging
            elif hasattr(result, 'output'):
                result_data = result.output
                response_str = str(result.output)
            else:
                result_data = str(result)
                response_str = str(result)
            
            # Prepare input data (if the metric accepts it)
            input_data = query  # Simple string for now, could be structured
            
            # Calculate score
            metric_fn = metadata.optimization_metric if metadata.optimization_metric else composite_metric
            
            # Try calling with new signature (result_data, input_data, expected)
            # Fall back to old signature if it fails
            try:
                score = metric_fn(
                    result_data=result_data,
                    input_data=input_data,
                    expected=expected,
                    keywords=keywords,
                    query=query  # For backward compatibility
                )
            except TypeError:
                # Fallback to old signature for backward compatibility
                score = metric_fn(
                    response=response_str,
                    query=query,
                    expected=expected,
                    keywords=keywords
                )
            
            scores.append(score)
            results.append({
                'query': query,
                'response': response_str,
                'expected': expected,
                'keywords': keywords,
                'score': score
            })
            
            if verbose:
                print(f"  [{i}/{len(examples)}] Score: {score:.3f}")
                print()
                
                # Show input fields (from example)
                for key, value in example.items():
                    if isinstance(value, (dict, list)):
                        print(f"{key}: {json.dumps(value, indent=2)}")
                    else:
                        print(f"{key}: {value}")
                
                print()
                
                # Show output field (agent response)
                print(f"response: {response_str}")
                print()
            
        except Exception as e:
            if verbose:
                print(f"  [{i}/{len(examples)}] Score: 0.000")
                print()
                
                # Show input fields (from example)
                for key, value in example.items():
                    if isinstance(value, (dict, list)):
                        print(f"{key}: {json.dumps(value, indent=2)}")
                    else:
                        print(f"{key}: {value}")
                
                print()
                
                # Show error as output
                print(f"response: Error - {e}")
                print()
            scores.append(0.0)
            results.append({
                'query': query,
                'response': f"Error: {e}",
                'expected': expected,
                'keywords': keywords,
                'score': 0.0
            })
    
    # Calculate aggregate metrics
    avg_score = sum(scores) / len(scores) if scores else 0.0
    
    metrics = {
        'average_score': avg_score,
        'min_score': min(scores) if scores else 0.0,
        'max_score': max(scores) if scores else 0.0,
        'num_tests': len(scores),
        'results': results
    }
    
    if verbose:
        print(f"\n{'='*60}")
        print("Evaluation Results")
        print(f"{'='*60}")
        print(f"Agent: {metadata.agent_name}")
        print(f"Model: {config['model']}")
        print(f"Average Score: {metrics['average_score']:.3f}")
        print(f"Min Score: {metrics['min_score']:.3f}")
        print(f"Max Score: {metrics['max_score']:.3f}")
        print(f"Number of Tests: {metrics['num_tests']}")
        print(f"{'='*60}")
    
    return metrics


async def run_optimize(
    metadata: Union[AgentMetadata, List[AgentMetadata]],
    save_results: bool = True,
    verbose: bool = True
) -> Dict[str, Dict[str, Any]]:
    """
    Optimize agent prompts using DSPY GEPA optimizer across all configured models.
    
    This function:
    1. Optimizes prompts for ALL models in metadata.models
    2. Saves the best prompt for each model to the JSON file
    3. Automatically enables the model with the highest metric score
    4. Ensures exactly one configuration is enabled after optimization
    
    Args:
        metadata: Single AgentMetadata or list of AgentMetadata instances
        save_results: If True, save optimized prompts to JSON files
        verbose: If True, print progress and results
        
    Returns:
        Dictionary mapping agent names to optimization results:
        - model_results: Dict of results per model
        - best_model: The model with highest score
        - best_score: The best metric score achieved
        
    Example:
        ```python
        metadata = AgentMetadata(
            agent_name="basic_agent",
            models=["openai:gpt-4o", "openai:gpt-4o-mini"],
            system_prompt="You are a helpful assistant",
            training_examples=[...],
            validation_examples=[...],
            auto_mode="light"
        )
        
        results = await run_optimize(metadata)
        print(f"Best model: {results['basic_agent']['best_model']}")
        print(f"Best score: {results['basic_agent']['best_score']:.3f}")
        ```
    """
    # Handle single metadata or list
    if isinstance(metadata, AgentMetadata):
        metadata_list = [metadata]
    else:
        metadata_list = metadata
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"DSPY GEPA Multi-Model Optimization")
        print(f"{'='*60}")
        print(f"Optimizing {len(metadata_list)} agent(s)...\n")
    
    results = {}
    
    for meta in metadata_list:
        if verbose:
            print(f"\n{'='*60}")
            print(f"Agent: {meta.agent_name}")
            print(f"Models to optimize: {', '.join(meta.models)}")
            print(f"Training examples: {len(meta.training_examples)}")
            print(f"Validation examples: {len(meta.validation_examples)}")
            print(f"{'='*60}")
        
        # Validate that we have necessary data
        if not meta.training_examples:
            print(f"⚠️  Warning: No training examples for {meta.agent_name}, skipping")
            results[meta.agent_name] = {"error": "No training examples"}
            continue
        
        if not meta.validation_examples:
            print(f"⚠️  Warning: No validation examples for {meta.agent_name}, skipping")
            results[meta.agent_name] = {"error": "No validation examples"}
            continue
        
        # Optimize for each model
        model_results = {}
        best_model = None
        best_score = -float('inf')
        
        for model in meta.models:
            if verbose:
                print(f"\n--- Optimizing with {model} ---")
            
            try:
                # Run DSPY optimization for this model
                optimized_prompt = await _dspy_optimize_agent(
                    agent_name=meta.agent_name,
                    model=model,
                    prompts_dir=meta.prompts_dir,
                    training_data=meta.training_examples,
                    validation_data=meta.validation_examples,
                    auto_mode=meta.auto_mode if meta.max_full_evals is None else None,
                    max_full_evals=meta.max_full_evals,
                    metadata=meta
                )
                
                # Load the config to get the metric score
                if meta.config_file.exists():
                    with open(meta.config_file, 'r') as f:
                        configs = json.load(f)
                    
                    # Find the config for this model
                    metric_score = None
                    for config in reversed(configs):
                        if config.get('model') == model and config.get('metric') is not None:
                            metric_score = config.get('metric')
                            break
                    
                    model_results[model] = {
                        'optimized_prompt': optimized_prompt,
                        'metric_score': metric_score,
                        'success': True
                    }
                    
                    # Track best model
                    if metric_score is not None and metric_score > best_score:
                        best_score = metric_score
                        best_model = model
                    
                    if verbose:
                        score_display = f"{metric_score:.4f}" if metric_score is not None else "0.0000"
                        print(f"✓ {model}: Optimized (score: {score_display})")
                else:
                    model_results[model] = {
                        'error': 'Config file not found',
                        'success': False
                    }
            
            except Exception as e:
                if verbose:
                    print(f"✗ {model}: Error - {e}")
                
                model_results[model] = {
                    'error': str(e),
                    'success': False
                }
        
        # Enable the best model and disable others
        if best_model and meta.config_file.exists():
            with open(meta.config_file, 'r') as f:
                configs = json.load(f)
            
            # Disable all configs first
            for config in configs:
                config['enabled'] = False
            
            # Enable the best model's config (most recent one for that model)
            for config in reversed(configs):
                if config.get('model') == best_model:
                    config['enabled'] = True
                    break
            
            # Save updated configs
            with open(meta.config_file, 'w') as f:
                json.dump(configs, f, indent=2)
            
            if verbose:
                print(f"\n✓ Enabled best model: {best_model} (score: {best_score:.4f})")
        
        results[meta.agent_name] = {
            'model_results': model_results,
            'best_model': best_model,
            'best_score': best_score,
            'success': len([r for r in model_results.values() if r.get('success')]) > 0
        }
    
    if verbose:
        print(f"\n{'='*60}")
        print("Multi-Model Optimization Summary")
        print(f"{'='*60}")
        for agent_name, result in results.items():
            if result.get('success'):
                best = result.get('best_model', 'Unknown')
                score = result.get('best_score', 0)
                num_success = len([r for r in result.get('model_results', {}).values() if r.get('success')])
                num_total = len(result.get('model_results', {}))
                print(f"✓ {agent_name}:")
                print(f"    Models optimized: {num_success}/{num_total}")
                print(f"    Best model: {best} (score: {score:.4f})")
            else:
                print(f"✗ {agent_name}: {result.get('error', 'Failed')}")
        print(f"{'='*60}\n")
    
    return results

