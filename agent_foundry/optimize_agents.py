"""
DSPY GEPA optimization for all agents in the project.

GEPA (Genetic-Pareto) is a reflective optimizer that adaptively evolves
textual components and can outperform reinforcement learning approaches.
"""
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
import dspy
from dspy.teleprompt import GEPA

from .agent_discovery import discover_agents, get_agent_config_files
from .dataset import get_training_examples, get_validation_examples
from .metrics import composite_metric
from .metrics_context import extract_context


class TaskAgentSignature(dspy.Signature):
    """Generic signature for task agent optimization."""
    query: str = dspy.InputField(desc="The user's query or request")
    response: str = dspy.OutputField(desc="The agent's response")


class ChatAgentSignature(dspy.Signature):
    """Generic signature for chat agent optimization with conversation history."""
    message: str = dspy.InputField(desc="The user's message")
    history: list = dspy.InputField(desc="Previous conversation history", default_factory=list)
    response: str = dspy.OutputField(desc="The agent's response")


class AgentModule(dspy.Module):
    """
    A DSPy module wrapper for agent optimization with tool support.

    Supports both task and chat agents:
    - Task agents: Use structured I/O, no conversation history
    - Chat agents: Support conversation history, can use structured I/O

    Uses dspy.ReAct when tools are provided, otherwise falls back to ChainOfThought.
    """

    def __init__(self, signature_class=None, tools=None, agent_type="task"):
        """
        Initialize agent module with optional custom signature and tools.

        Args:
            signature_class: Optional DSPy Signature class. If None, uses appropriate generic signature.
            tools: Optional list of tool functions the agent can call.
            agent_type: Either "task" or "chat" to determine signature type.
        """
        super().__init__()
        self.agent_type = agent_type

        # Use appropriate generic signature if none provided
        if signature_class is None:
            if agent_type == "chat":
                signature_class = ChatAgentSignature
            else:
                signature_class = TaskAgentSignature

        self.signature_class = signature_class
        self.tools = tools or []

        # Use ReAct when tools are available, otherwise ChainOfThought
        if self.tools:
            print(f"  Using dspy.ReAct with {len(self.tools)} tools: {[t.__name__ for t in self.tools]}")
            # ReAct enables reasoning + action cycles with tools
            self.agent = dspy.ReAct(signature_class, tools=self.tools)
        else:
            print("  Using dspy.ChainOfThought (no tools)")
            self.agent = dspy.ChainOfThought(signature_class)

    def forward(self, **kwargs) -> dspy.Prediction:
        """
        Forward pass that accepts keyword arguments matching the signature.

        For task agents: forward(query=...) or forward(field1=..., field2=...)
        For chat agents: forward(message=..., history=[...])

        When tools are present, ReAct will:
        1. Reason about what action to take
        2. Call appropriate tools
        3. Use tool results to form final response
        """
        return self.agent(**kwargs)


def create_gepa_metric(keywords: Optional[List[str]] = None, agent_type: str = "task"):
    """
    Create a GEPA-compatible metric function that returns score with feedback.

    GEPA requires metrics to accept 5 arguments and can return textual feedback
    to guide optimization.

    Args:
        keywords: Optional keywords to check for in responses
        agent_type: Either "task" or "chat" to determine field names

    Returns:
        A metric function compatible with GEPA
    """
    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        """
        GEPA metric that provides both score and feedback.

        Args:
            gold: The gold example (dspy.Example)
            pred: The predicted output (dspy.Prediction)
            trace: Optional full execution trace
            pred_name: Optional name of the predictor being optimized
            pred_trace: Optional trace of the specific predictor

        Returns:
            dspy.Prediction with score and feedback, or just a float score
        """
        # Extract query/message and response
        # Chat agents use 'message', task agents use 'query'
        if agent_type == "chat":
            query = gold.message if hasattr(gold, 'message') else (gold.query if hasattr(gold, 'query') else "")
        else:
            query = gold.query if hasattr(gold, 'query') else ""

        response = pred.response if hasattr(pred, 'response') else str(pred)
        
        # Get expected values from gold example
        example_keywords = gold.keywords if hasattr(gold, 'keywords') else keywords
        expected = gold.expected if hasattr(gold, 'expected') else None

        # Extract context from DSPy trace data
        context = extract_context(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)

        # Calculate score using composite metric with context
        score = composite_metric(
            response=response,
            query=query,
            expected=expected,
            keywords=example_keywords,
            trace=trace,
            pred=pred,
            pred_trace=pred_trace,
            pred_name=pred_name,
            context=context
        )
        
        # Generate feedback for GEPA
        feedback_parts = []

        # Score interpretation
        if score >= 0.8:
            feedback_parts.append(f"Strong response (score: {score:.2f})")
        elif score >= 0.6:
            feedback_parts.append(f"Good response (score: {score:.2f})")
        elif score >= 0.4:
            feedback_parts.append(f"Moderate response (score: {score:.2f})")
        else:
            feedback_parts.append(f"Weak response (score: {score:.2f})")

        # Add context-based feedback
        if context:
            # Cost feedback
            cost = context.get_llm_cost()
            if cost > 0.05:
                feedback_parts.append(f"High cost evaluation (${cost:.4f})")
            elif cost > 0:
                feedback_parts.append(f"Cost: ${cost:.4f}")

            # Latency feedback
            latency = context.get_latency_ms()
            if latency > 5000:
                feedback_parts.append(f"Slow response ({latency:.0f}ms)")
            elif latency > 0:
                feedback_parts.append(f"Latency: {latency:.0f}ms")

            # Token usage feedback
            tokens = context.get_total_tokens()
            if tokens > 0:
                feedback_parts.append(f"Tokens: {tokens}")

            # Tool usage feedback
            tool_count = context.get_tool_call_count()
            if tool_count > 0:
                feedback_parts.append(f"Tools used: {tool_count}")
        
        # Check response length
        if len(response) < 20:
            feedback_parts.append("Response is too brief; provide more detail")
        elif len(response) > 500:
            feedback_parts.append("Response is too verbose; be more concise")
        
        # Check for keyword coverage
        if example_keywords:
            response_lower = response.lower()
            missing_keywords = [kw for kw in example_keywords if kw.lower() not in response_lower]
            if missing_keywords:
                feedback_parts.append(f"Missing important concepts: {', '.join(missing_keywords[:3])}")
            elif len(missing_keywords) == 0:
                feedback_parts.append("Good coverage of key concepts")
        
        # Check for query relevance
        if query:
            query_words = set(query.lower().split())
            response_words = set(response.lower().split())
            overlap = len(query_words & response_words)
            if overlap < len(query_words) * 0.3:
                feedback_parts.append("Response should address more aspects of the query")
        
        # Check response quality
        if not response.strip().endswith(('.', '!', '?')):
            feedback_parts.append("Response should end with proper punctuation")
        
        feedback = "; ".join(feedback_parts)
        
        # Return as dspy.Prediction with score and feedback
        return dspy.Prediction(score=score, feedback=feedback)
    
    return metric


def load_agent_config(agent_name: str, prompts_dir: Path) -> List[Dict[str, Any]]:
    """Load agent configuration from JSON file."""
    config_file = prompts_dir / f"{agent_name}.json"
    
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file}")
    
    with open(config_file, 'r') as f:
        configs = json.load(f)
    
    return configs


def save_optimized_config(
    agent_name: str,
    model: str,
    optimized_prompt: str,
    prompts_dir: Path,
    original_config: Dict[str, Any],
    metric_score: Optional[float] = None
) -> None:
    """
    Save optimized prompt to the agent's configuration file.
    
    This appends the new optimized configuration to the JSON file.
    Old results are cleared at the start of optimization in optimize_all_agents().
    
    Args:
        agent_name: Name of the agent
        model: Model identifier
        optimized_prompt: The DSPy-optimized system prompt (not the original)
        prompts_dir: Directory containing prompt configurations
        original_config: Original configuration (not used, kept for API compatibility)
        metric_score: The metric score achieved by this prompt during optimization
    """
    config_file = prompts_dir / f"{agent_name}.json"
    
    # Load existing configurations (may be empty if just cleared)
    try:
        configs = load_agent_config(agent_name, prompts_dir)
    except (FileNotFoundError, json.JSONDecodeError):
        configs = []
    
    # Create new optimized configuration
    optimized_config = {
        "system_prompt": optimized_prompt,
        "model": model,
        "enabled": False,  # Will be set to True for best model later
        "metric": round(metric_score, 4) if metric_score is not None else None
    }
    
    # Add the new optimized config
    configs.append(optimized_config)
    print(f"✓ Saved optimized configuration for {agent_name} with model {model}" +
          (f" (metric: {metric_score:.4f})" if metric_score is not None else ""))
    
    # Save back to file
    with open(config_file, 'w') as f:
        json.dump(configs, f, indent=2)


async def optimize_agent(
    agent_name: str,
    model: str,
    prompts_dir: Path,
    training_data: List[Dict[str, Any]],
    validation_data: List[Dict[str, Any]],
    auto_mode: Optional[str] = "medium",
    max_full_evals: Optional[int] = None,
    metadata = None  # AgentMetadata, for structured I/O support
) -> Optional[str]:
    """
    Optimize a single agent using GEPA (Genetic-Pareto optimizer).
    
    GEPA is DSPY's most advanced optimizer that uses genetic algorithms
    with Pareto optimization to find the best prompts.
    
    Args:
        agent_name: Name of the agent to optimize
        model: Model to use for optimization
        prompts_dir: Directory containing prompt configurations
        training_data: Training dataset
        validation_data: Validation dataset
        auto_mode: GEPA optimization mode: 'light', 'medium', or 'heavy'
                   Set to None if using max_full_evals
        max_full_evals: Maximum number of full evaluations (overrides auto_mode)
                        Use for quick testing (e.g., 5 for very fast validation)
        metadata: Optional AgentMetadata for structured I/O support
        
    Returns:
        Optimized system prompt or None if optimization fails
    """
    print(f"\n{'='*60}")
    print(f"Optimizing agent: {agent_name}")
    print(f"Model: {model}")
    print(f"{'='*60}\n")
    
    try:
        # Convert model format from pydantic-ai format (provider:model) to DSPy format
        # e.g., "openai:gpt-4o" -> "gpt-4o"
        dspy_model = model.split(":")[-1] if ":" in model else model
        
        # Check if this is a reasoning model (o1, o3, gpt-5, etc.)
        # Reasoning models have special requirements for temperature and max_tokens
        is_reasoning_model = any(pattern in dspy_model.lower() for pattern in ['o1', 'o3', 'gpt-5'])
        
        # Set up DSPy with a proper LM
        # Use dspy.LM instead of PydanticAgentBaseLM for GEPA compatibility
        if is_reasoning_model:
            # Reasoning models require temperature=1.0 and max_tokens >= 16000
            print(f"Detected reasoning model: {dspy_model}")
            print("  Using temperature=1.0 and max_tokens=16000")
            lm = dspy.LM(model=dspy_model, temperature=1.0, max_tokens=16000)
            reflection_temp = 1.0
            reflection_max_tokens = 16000
        else:
            # Regular models use standard settings
            lm = dspy.LM(model=dspy_model, temperature=0.7, max_tokens=2000)
            reflection_temp = 1.0
            reflection_max_tokens = 8000
        
        dspy.settings.configure(lm=lm)
        
        print(f"Configured DSPy with model: {dspy_model}")
        
        # Determine agent type from metadata
        agent_type = "task"  # Default
        if metadata is not None:
            agent_type = metadata.agent_type

        # Get signature class from metadata or use generic
        signature_class = None
        input_fields = ['query']  # Default input field for task agents

        if metadata is not None:
            signature_class = metadata.get_dspy_signature_class()

            # Determine input fields based on agent type
            if agent_type == "chat":
                # Chat agents use 'message' and 'history' fields
                input_fields = ['message', 'history']
            else:
                # Task agents use structured input fields or default 'query'
                if metadata.result_type is not None:
                    # If we have structured types, extract input field names
                    if metadata.deps_type is not None and hasattr(metadata.deps_type, 'model_fields'):
                        input_fields = list(metadata.deps_type.model_fields.keys())
                    else:
                        input_fields = ['query']  # Default

        # Prepare datasets
        # For chat agents, ensure examples have 'message' and 'history' fields
        if agent_type == "chat":
            processed_training = []
            for ex in training_data:
                # Convert 'query' to 'message' if needed
                if 'query' in ex and 'message' not in ex:
                    ex = {**ex, 'message': ex['query']}
                # Add empty history if not present
                if 'history' not in ex:
                    ex = {**ex, 'history': []}
                processed_training.append(ex)

            processed_validation = []
            for ex in validation_data:
                if 'query' in ex and 'message' not in ex:
                    ex = {**ex, 'message': ex['query']}
                if 'history' not in ex:
                    ex = {**ex, 'history': []}
                processed_validation.append(ex)

            trainset = [dspy.Example(**ex).with_inputs(*input_fields) for ex in processed_training]
            valset = [dspy.Example(**ex).with_inputs(*input_fields) for ex in processed_validation]
        else:
            # Task agents use examples as-is
            trainset = [dspy.Example(**ex).with_inputs(*input_fields) for ex in training_data]
            valset = [dspy.Example(**ex).with_inputs(*input_fields) for ex in validation_data]

        # Get tools from metadata if available
        tools = metadata.tools if metadata is not None else []

        # Create the module with appropriate signature, tools, and agent type
        print(f"\nCreating optimization module:")
        print(f"  Agent type: {agent_type}")
        print(f"  Signature: {signature_class.__name__ if signature_class else ('ChatAgentSignature' if agent_type == 'chat' else 'TaskAgentSignature')}")
        if tools:
            print(f"  Tools: {[t.__name__ for t in tools]}")
        module = AgentModule(signature_class=signature_class, tools=tools, agent_type=agent_type)
        
        # Create the GEPA-compatible metric for the appropriate agent type
        metric = create_gepa_metric(agent_type=agent_type)
        
        # Initialize GEPA optimizer
        print("Initializing GEPA (Genetic-Pareto) optimizer...")
        print("This optimizer uses genetic algorithms for advanced prompt evolution.")
        
        # GEPA requires a reflection_lm - use the same model (already converted format)
        reflection_lm = dspy.LM(model=dspy_model, temperature=reflection_temp, max_tokens=reflection_max_tokens)
        
        # Configure GEPA optimizer based on mode
        if max_full_evals is not None:
            # Quick testing mode with specific number of evaluations
            print(f"Using quick test mode with {max_full_evals} full evaluations")
            print("  - This is for quick validation of the optimization pipeline")
            optimizer = GEPA(
                metric=metric,
                max_full_evals=max_full_evals,
                reflection_lm=reflection_lm,
                reflection_minibatch_size=min(3, len(trainset)),
                use_merge=True,
                max_merge_invocations=1,  # Reduced for quick testing
                num_threads=1,
                seed=0,
            )
        elif auto_mode == "light":
            # Light mode: very fast with just 2 iterations per model
            print(f"Using 'light' optimization mode")
            print("  - Very fast experimentation (2 iterations per model, ~2-5 mins)")
            optimizer = GEPA(
                metric=metric,
                max_full_evals=2,  # Just 2 iterations for fast testing
                reflection_lm=reflection_lm,
                reflection_minibatch_size=min(3, len(trainset)),
                use_merge=True,
                max_merge_invocations=1,
                num_threads=1,
                seed=0,
            )
        else:
            # Standard auto mode (medium or heavy)
            print(f"Using '{auto_mode}' optimization mode")
            if auto_mode == "medium":
                print("  - Balanced optimization (~30 mins)")
            elif auto_mode == "heavy":
                print("  - Thorough optimization (~1-2 hours)")
            
            optimizer = GEPA(
                metric=metric,
                auto=auto_mode,  # 'medium' or 'heavy'
                reflection_lm=reflection_lm,
                reflection_minibatch_size=min(3, len(trainset)),
                use_merge=True,
                max_merge_invocations=3,
                num_threads=1,
                seed=0,
            )
        
        # Run optimization
        print(f"Running optimization with {len(trainset)} training examples...")
        print(f"This may take several minutes...\n")
        
        optimized_module = optimizer.compile(
            module,
            trainset=trainset,
            valset=valset,
        )
        
        # Evaluate the optimized module on validation set to get final score
        print("\nEvaluating optimized module on validation set...")
        from dspy.evaluate import Evaluate
        evaluator = Evaluate(devset=valset, metric=metric, num_threads=1, display_progress=True)
        eval_result = evaluator(optimized_module)
        
        # Extract the actual score from the EvaluationResult
        # The result can be a float or an object with score attribute
        if hasattr(eval_result, 'score'):
            final_score = eval_result.score
        elif hasattr(eval_result, '__float__'):
            final_score = float(eval_result)
        else:
            # Fallback: try to extract from string representation or use as-is
            try:
                final_score = float(eval_result)
            except (TypeError, ValueError):
                print(f"Warning: Could not extract numeric score from evaluation result: {eval_result}")
                final_score = None
        
        if final_score is not None:
            print(f"Final validation score: {final_score:.4f}")
        
        # Extract optimized prompt from DSPy module
        # DSPy stores optimized prompts in the predictor's signature or instructions
        optimized_prompt = None
        
        if hasattr(optimized_module, 'agent'):
            predictor = optimized_module.agent
            
            # Primary method: Extract from state (GEPA stores optimized prompts here)
            try:
                state = predictor.dump_state()
                if isinstance(state, dict) and 'predict' in state:
                    predict_state = state['predict']
                    
                    # Check if signature has instructions
                    if 'signature' in predict_state:
                        sig = predict_state['signature']
                        if hasattr(sig, 'instructions') and sig.instructions:
                            optimized_prompt = sig.instructions
                        elif isinstance(sig, dict) and 'instructions' in sig:
                            optimized_prompt = sig['instructions']
            except Exception:
                pass
            
            # Fallback: Try extended signature
            if not optimized_prompt and hasattr(predictor, 'extended_signature'):
                sig = predictor.extended_signature
                if hasattr(sig, 'instructions') and sig.instructions:
                    optimized_prompt = sig.instructions
                elif hasattr(sig, '__doc__') and sig.__doc__:
                    optimized_prompt = sig.__doc__
            
            # Fallback: Try instructions directly
            if not optimized_prompt and hasattr(predictor, 'instructions'):
                optimized_prompt = predictor.instructions
            
            # Fallback: Try signature's instructions
            if not optimized_prompt and hasattr(predictor, 'signature'):
                sig = predictor.signature
                if hasattr(sig, 'instructions') and sig.instructions:
                    optimized_prompt = sig.instructions
        
        # If we couldn't extract an optimized prompt, generate a descriptive one
        if not optimized_prompt or optimized_prompt.strip() == "":
            print("⚠️  Warning: Could not extract optimized prompt from DSPy module")
            print("    Using generic optimized prompt description")
            score_str = f"{final_score:.4f}" if final_score is not None else "N/A"
            optimized_prompt = (
                f"AI assistant optimized with GEPA optimizer on {len(trainset)} training examples. "
                f"This prompt was automatically generated to maximize performance on the validation set "
                f"(validation score: {score_str})."
            )
        else:
            print(f"✓ Extracted optimized prompt ({len(optimized_prompt)} characters)")
        
        # Save the optimized configuration with metric score
        save_optimized_config(
            agent_name=agent_name,
            model=model,
            optimized_prompt=optimized_prompt,
            prompts_dir=prompts_dir,
            original_config={},  # Not used, kept for API compatibility
            metric_score=final_score
        )
        
        print(f"\n✓ Optimization complete for {agent_name}")
        return optimized_prompt
        
    except Exception as e:
        print(f"\n✗ Error optimizing {agent_name}: {e}")
        import traceback
        traceback.print_exc()
        return None


async def optimize_all_agents(
    models: Optional[List[str]] = None,
    agent_names: Optional[List[str]] = None,
    prompts_dir: Optional[Path] = None,
    auto_mode: Optional[str] = "medium",
    max_full_evals: Optional[int] = None
) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Optimize all agents in the project.
    
    If models is None, loads models from each agent's AgentMetadata.
    
    Args:
        models: List of models to optimize for (default: load from AgentMetadata)
        agent_names: List of specific agent names to optimize (default: all)
        prompts_dir: Directory containing prompt configurations
        auto_mode: GEPA optimization mode: 'light', 'medium', or 'heavy'
        max_full_evals: Maximum number of full evaluations (overrides auto_mode)
        
    Returns:
        Dictionary mapping agent names to optimized prompts by model
    """
    if prompts_dir is None:
        prompts_dir = Path(__file__).parent / "prompts"
    
    # Discover agents from the modules specified in AGENT_MODULES env var
    try:
        discovered_agents = discover_agents()
    except ValueError as e:
        print(f"Error: {e}")
        return {}
    
    # Filter to specific agents if agent_names provided
    if agent_names is not None:
        agents_to_optimize = {name: agent for name, agent in discovered_agents.items() if name in agent_names}
        if not agents_to_optimize:
            print(f"Error: None of the specified agents {agent_names} were found in discovered agents")
            return {}
    else:
        agents_to_optimize = discovered_agents
    
    agent_names = list(agents_to_optimize.keys())
    
    print(f"\nFound {len(agent_names)} agent(s) to optimize: {', '.join(agent_names)}")
    
    # Clear all old results for agents being optimized
    print("\nClearing old optimization results...")
    for agent_name, agent_metadata in agents_to_optimize.items():
        config_file = agent_metadata.config_file
        if config_file.exists():
            # Start with empty list - all old results will be replaced
            with open(config_file, 'w') as f:
                json.dump([], f, indent=2)
            print(f"✓ Cleared old results for {agent_name}")
    
    # Get models from AgentMetadata if not specified
    models_by_agent = {}
    if models is None:
        print("\nLoading models from AgentMetadata...")
        for agent_name, agent_metadata in agents_to_optimize.items():
            if agent_metadata.models:
                models_by_agent[agent_name] = agent_metadata.models
                print(f"✓ {agent_name}: {', '.join(agent_metadata.models)}")
            else:
                print(f"⚠️  {agent_name} has no models configured")
    
    # If we didn't get models from metadata and none were provided, use default
    if not models_by_agent and models is None:
        models = ["openai:gpt-4o"]
        print(f"\nUsing default model: {models[0]}")
    
    # Optimize each agent
    results = {}
    for agent_name in agent_names:
        agent_metadata = agents_to_optimize[agent_name]
        
        # Use agent-specific models, provided models, or default
        agent_models = models_by_agent.get(agent_name, models if models else ["openai:gpt-4o"])
        
        # Use agent's own datasets
        training_data = agent_metadata.training_examples
        validation_data = agent_metadata.validation_examples
        
        print(f"\n{'='*60}")
        print(f"Agent: {agent_name}")
        print(f"Models to optimize: {', '.join(agent_models)}")
        print(f"Training examples: {len(training_data)}")
        print(f"Validation examples: {len(validation_data)}")
        print(f"{'='*60}\n")
        
        results[agent_name] = {}
        model_scores = {}
        
        for model in agent_models:
            print(f"--- Optimizing with {model} ---")
            optimized_prompt = await optimize_agent(
                agent_name=agent_name,
                model=model,
                prompts_dir=agent_metadata.prompts_dir,
                training_data=training_data,
                validation_data=validation_data,
                auto_mode=auto_mode,
                max_full_evals=max_full_evals,
                metadata=agent_metadata
            )
            results[agent_name][model] = optimized_prompt
            
            # Get metric score
            config_file = agent_metadata.config_file
            if config_file.exists() and optimized_prompt:
                with open(config_file, 'r') as f:
                    configs = json.load(f)
                
                for config in reversed(configs):
                    if config.get('model') == model and config.get('metric') is not None:
                        model_scores[model] = config.get('metric')
                        print(f"✓ {model}: score={model_scores[model]:.4f}\n")
                        break
        
        # Enable the best model
        if model_scores:
            best_model = max(model_scores, key=model_scores.get)
            best_score = model_scores[best_model]
            
            config_file = prompts_dir / f"{agent_name}.json"
            with open(config_file, 'r') as f:
                configs = json.load(f)
            
            # Disable all
            for config in configs:
                config['enabled'] = False
            
            # Enable best (most recent for that model)
            for config in reversed(configs):
                if config.get('model') == best_model:
                    config['enabled'] = True
                    break
            
            with open(config_file, 'w') as f:
                json.dump(configs, f, indent=2)
            
            print(f"✓ Enabled best model: {best_model} (score: {best_score:.4f})")
    
    print(f"\n{'='*60}")
    print("Multi-Model Optimization Summary")
    print(f"{'='*60}")
    for agent_name, model_results in results.items():
        print(f"\n{agent_name}:")
        for model, prompt in model_results.items():
            status = "✓ Success" if prompt else "✗ Failed"
            print(f"  {model}: {status}")
    
    return results


async def main():
    """Main entry point for optimization."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimize agents using DSPY GEPA")
    parser.add_argument(
        "--agents",
        nargs="+",
        help="Specific agent names to optimize (default: all)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to optimize for (default: load from AgentMetadata)"
    )
    parser.add_argument(
        "--auto-mode",
        type=str,
        choices=["light", "medium", "heavy"],
        default="medium",
        help="GEPA optimization mode: light (fast), medium (balanced), heavy (thorough)"
    )
    parser.add_argument(
        "--max-full-evals",
        type=int,
        default=None,
        help="Maximum number of full evaluations (overrides auto-mode). Use 5 for quick testing."
    )
    
    args = parser.parse_args()
    
    await optimize_all_agents(
        models=args.models,
        agent_names=args.agents,
        auto_mode=args.auto_mode if args.max_full_evals is None else None,
        max_full_evals=args.max_full_evals
    )


if __name__ == "__main__":
    asyncio.run(main())

