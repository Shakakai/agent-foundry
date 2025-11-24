"""
Agent Metadata Class for unified agent configuration and optimization.

This module provides a centralized way to define agents with all necessary
metadata for both pydantic-ai execution and DSPY optimization.

Supports two agent types:
- task: Standalone agents for specific tasks with structured outputs
- chat: Interactive conversational agents with message history support
"""
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable, Type, Literal
from pathlib import Path
import os
import json

try:
    from pydantic import BaseModel
except ImportError:
    BaseModel = None  # type: ignore


@dataclass(repr=False)
class AgentMetadata:
    """
    Metadata for an agent that can be used for both pydantic-ai execution
    and DSPY optimization.

    Supports two agent types:
    - task: Standalone agents for completing specific tasks with structured outputs
    - chat: Interactive conversational agents with message history support

    This class contains all configuration needed to:
    1. Instantiate and run a pydantic-ai agent
    2. Run DSPY optimization on the agent's prompts
    3. Evaluate the agent's performance

    Attributes:
        # Core identification
        agent_name: Unique identifier for the agent (used in filenames)
        agent_type: Type of agent - "task" or "chat" (default: "task")

        # Pydantic-AI configuration
        system_prompt: The default system prompt for the agent
        default_model: Default model to use if no optimization exists
        models: List of models to optimize/test
        temperature: Optional temperature for LLM sampling
        max_tokens: Optional max tokens for responses
        retries: Optional number of retry attempts
        tools: List of tools (functions) the agent can use

        # Structured I/O configuration
        deps_type: Type for input dependencies (e.g., Pydantic BaseModel)
        result_type: Type for output results (REQUIRED for task agents, optional for chat)

        # DSPY optimization configuration
        training_examples: Examples for optimization training
        validation_examples: Examples for optimization validation
        test_examples: Examples for final evaluation

        # Optimization settings
        optimization_metric: Callable metric function for DSPY
        auto_mode: GEPA optimization mode ('light', 'medium', 'heavy')
        max_full_evals: Optional manual control of optimization iterations

        # Storage
        prompts_dir: Directory where prompt configurations are stored
        datasets_dir: Directory where dataset files are stored
    """

    # Core identification (required fields first)
    agent_name: str
    agent_type: Literal["task", "chat"] = "task"  # NEW: Agent type

    # Default configuration (used when agent hasn't been optimized yet)
    system_prompt: str = "You are a helpful AI assistant."
    default_model: Optional[str] = None  # Default model to use if no optimization exists

    # Models configuration
    models: List[str] = field(default_factory=list)  # All models to optimize/test

    # Optional Pydantic-AI configuration
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 2000
    retries: Optional[int] = 2
    tools: List[Callable] = field(default_factory=list)  # Tools the agent can use

    # Structured I/O configuration (Pydantic types)
    deps_type: Optional[Type] = None  # Input dependencies type (e.g., BaseModel)
    result_type: Optional[Type] = None  # Output result type (REQUIRED for task agents)
    
    # DSPY optimization configuration
    training_examples: List[Dict[str, Any]] = field(default_factory=list)
    validation_examples: List[Dict[str, Any]] = field(default_factory=list)
    test_examples: List[Dict[str, Any]] = field(default_factory=list)
    
    # Optimization settings
    optimization_metric: Optional[Callable] = None
    auto_mode: str = "medium"
    max_full_evals: Optional[int] = None
    
    # Storage configuration
    prompts_dir: Optional[Path] = None
    datasets_dir: Optional[Path] = None
    
    def __post_init__(self):
        """
        Initialize directory paths and load datasets.

        Validates agent configuration based on agent_type:
        - task agents: Must have result_type defined
        - chat agents: Optional result_type for structured responses

        Requires environment variables:
        - AGENT_PROMPTS_DIR: Directory containing optimized prompt configurations
        - AGENT_DATASETS_DIR: Directory containing agent dataset JSON files
        """
        # Validate agent_type
        if self.agent_type not in ("task", "chat"):
            raise ValueError(
                f"Invalid agent_type '{self.agent_type}' for agent '{self.agent_name}'. "
                f"Must be 'task' or 'chat'"
            )

        # Validate type-specific requirements
        if self.agent_type == "task":
            if self.result_type is None:
                raise ValueError(
                    f"Task agent '{self.agent_name}' must have result_type defined. "
                    f"Task agents require structured output types. "
                    f"If you want an agent without structured output, use agent_type='chat'"
                )

        # Prompts directory - REQUIRED via environment variable
        if self.prompts_dir is None:
            prompts_env = os.environ.get('AGENT_PROMPTS_DIR')
            if not prompts_env:
                raise ValueError(
                    "AGENT_PROMPTS_DIR environment variable is required. "
                    "Set it to the directory where optimized prompts are stored.\n"
                    "Example: export AGENT_PROMPTS_DIR=/path/to/prompts"
                )
            self.prompts_dir = Path(prompts_env)
        else:
            self.prompts_dir = Path(self.prompts_dir)

        # Datasets directory - REQUIRED via environment variable
        if self.datasets_dir is None:
            datasets_env = os.environ.get('AGENT_DATASETS_DIR')
            if not datasets_env:
                raise ValueError(
                    "AGENT_DATASETS_DIR environment variable is required. "
                    "Set it to the directory where agent datasets are stored.\n"
                    "Example: export AGENT_DATASETS_DIR=/path/to/datasets"
                )
            self.datasets_dir = Path(datasets_env)
        else:
            self.datasets_dir = Path(self.datasets_dir)

        # Validate that models list is not empty
        if not self.models:
            raise ValueError(f"AgentMetadata for '{self.agent_name}' must have at least one model in 'models' list")

        # Set default_model to first model in list if not specified
        if self.default_model is None and self.models:
            self.default_model = self.models[0]

        # Auto-load datasets if they exist
        self._load_datasets()
    
    def _load_datasets(self):
        """
        Load datasets from JSON file based on agent_name.
        
        Supports two dataset formats:
        
        1. Legacy format (simple):
           {"query": "...", "expected": "...", "keywords": [...], "context": ...}
        
        2. Structured format (recommended):
           For TaskAgents:
           {"input": {...}, "expected_output": {...}, "keywords": [...]}
           
           For ChatAgents:
           {"input": {"conversation_history": [...], "user_message": "..."},
            "expected_output": {...}, "keywords": [...]}
        
        Structured format is automatically normalized to the format expected by
        the optimization system.
        
        Expected JSON structure:
        {
            "training": [...],
            "validation": [...],
            "test": [...]
        }
        
        If the dataset file doesn't exist or any section is missing,
        the existing values in the dataclass are preserved.
        """
        dataset_file = self.datasets_dir / f"{self.agent_name}.json"
        
        if not dataset_file.exists():
            # If no dataset file exists, keep existing values (may be empty)
            return
        
        try:
            with open(dataset_file, 'r') as f:
                datasets = json.load(f)
            
            # Normalize and load datasets
            if 'training' in datasets and not self.training_examples:
                self.training_examples = self._normalize_dataset(datasets['training'])
            
            if 'validation' in datasets and not self.validation_examples:
                self.validation_examples = self._normalize_dataset(datasets['validation'])
            
            if 'test' in datasets and not self.test_examples:
                self.test_examples = self._normalize_dataset(datasets['test'])
                
        except (json.JSONDecodeError, IOError) as e:
            # If there's an error loading the file, keep existing values
            print(f"Warning: Could not load datasets for '{self.agent_name}': {e}")
            pass
    
    def _normalize_dataset(self, examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Normalize dataset examples to the format expected by optimization code.
        
        Converts structured format to legacy format for compatibility.
        """
        normalized = []
        
        for example in examples:
            # If already in legacy format (has 'query' key), use as-is
            if 'query' in example:
                normalized.append(example)
                continue
            
            # Handle structured format
            if 'input' in example:
                normalized_ex = {
                    'keywords': example.get('keywords', []),
                    'expected': None  # Will be populated below
                }
                
                input_data = example['input']
                
                if self.is_chat_agent():
                    # ChatAgent: Extract user_message from input
                    normalized_ex['query'] = input_data.get('user_message', '')
                    normalized_ex['history'] = input_data.get('conversation_history', [])
                    
                    # For chat, expected is typically the response text
                    if 'expected_output' in example:
                        expected_out = example['expected_output']
                        if isinstance(expected_out, dict):
                            # Extract response field if it exists
                            normalized_ex['expected'] = expected_out.get('response', str(expected_out))
                        else:
                            normalized_ex['expected'] = str(expected_out)
                else:
                    # TaskAgent: Extract query from input
                    if isinstance(input_data, dict):
                        # If input has a 'query' field, use it
                        normalized_ex['query'] = input_data.get('query', str(input_data))
                        normalized_ex['context'] = {k: v for k, v in input_data.items() if k != 'query'}
                    else:
                        normalized_ex['query'] = str(input_data)
                        normalized_ex['context'] = None
                    
                    # For task agents, expected could be the full output or a specific field
                    if 'expected_output' in example:
                        expected_out = example['expected_output']
                        if isinstance(expected_out, dict):
                            # Try to extract a simple expected value for metrics
                            # Look for common fields like 'answer', 'result', 'value'
                            if 'answer' in expected_out:
                                normalized_ex['expected'] = expected_out['answer']
                            elif 'result' in expected_out:
                                normalized_ex['expected'] = expected_out['result']
                            else:
                                # Use the whole output as expected
                                normalized_ex['expected'] = expected_out
                        else:
                            normalized_ex['expected'] = expected_out
                
                normalized.append(normalized_ex)
            else:
                # Unknown format, keep as-is
                normalized.append(example)
        
        return normalized
    
    @property
    def dataset_file(self) -> Path:
        """Get the path to this agent's dataset file."""
        return self.datasets_dir / f"{self.agent_name}.json"
    
    @property
    def config_file(self) -> Path:
        """Get the path to this agent's configuration file."""
        return self.prompts_dir / f"{self.agent_name}.json"
    
    def to_pydantic_ai_kwargs(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Convert metadata to kwargs for pydantic-ai Agent initialization.
        
        If config is provided, uses that.
        Otherwise, tries to load optimized config from JSON.
        If no optimized config exists, uses the default system_prompt and default_model.
        
        Args:
            config: Configuration dict with 'model' and 'system_prompt'.
                    If None, loads from JSON or uses defaults.
        
        Returns:
            Dictionary of arguments for Agent()
        """
        if config is None:
            # Try to get optimized config from JSON
            config = self.get_active_config()
            if not config:
                # No optimized config - use defaults from AgentMetadata
                config = {
                    "model": self.default_model,
                    "system_prompt": self.system_prompt
                }
        
        model_str = config["model"]
        
        # Check if this is a reasoning model (o1, o3, gpt-5, etc.)
        # Extract just the model name without provider prefix
        model_name = model_str.split(":")[-1] if ":" in model_str else model_str
        is_reasoning_model = any(pattern in model_name.lower() for pattern in ['o1', 'o3', 'gpt-5'])
        
        kwargs = {
            "model": model_str,
            "system_prompt": config["system_prompt"],
        }
        
        # Add optional parameters if set, with special handling for reasoning models
        if self.retries is not None:
            kwargs["retries"] = self.retries
        
        # Reasoning models have specific requirements
        # Note: pydantic-ai may handle this internally, but we set it explicitly
        if is_reasoning_model:
            # For reasoning models, don't override temperature/max_tokens if not needed
            # pydantic-ai will use appropriate defaults
            pass
        
        # Add tools if provided
        if self.tools:
            kwargs["tools"] = self.tools
        
        # Note: deps_type and result_type are NOT passed as kwargs
        # They are type parameters for Agent[deps_type, result_type]
        # The caller (run_agent, run_eval) handles this
        
        return kwargs
    
    def to_dspy_config(self, model: str) -> Dict[str, Any]:
        """
        Convert metadata to configuration for DSPY optimization.
        
        Args:
            model: The specific model to optimize for
        
        Returns:
            Dictionary of DSPY optimization parameters
        """
        # Convert model format from pydantic-ai to DSPY
        dspy_model = model.split(":")[-1] if ":" in model else model
        
        config = {
            "agent_name": self.agent_name,
            "model": model,
            "dspy_model": dspy_model,
            "training_data": self.training_examples,
            "validation_data": self.validation_examples,
            "test_data": self.test_examples,
            "prompts_dir": self.prompts_dir,
            "auto_mode": self.auto_mode,
            "max_full_evals": self.max_full_evals,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        
        if self.optimization_metric:
            config["metric"] = self.optimization_metric
        
        return config
    
    def get_dspy_signature_class(self):
        """
        Generate a DSPy Signature class from the agent's type definitions using
        the functional interface (type() constructor).
        
        This creates a signature with:
        - Instructions from the agent's system_prompt (used by DSPy for optimization)
        - Input fields from deps_type (Pydantic BaseModel) or default 'query' field
        - Output fields from result_type (Pydantic BaseModel) or default 'response' field
        
        The signature class is created using Python's type() functional interface,
        which dynamically generates a class at runtime.
        
        Returns:
            A DSPy Signature class with proper annotations and field descriptors
        """
        import dspy
        
        # If no result_type is defined, use generic signature with system_prompt as docstring
        if self.result_type is None:
            # Use functional interface to create generic signature
            signature_class = type(
                f'{self.agent_name}Signature',
                (dspy.Signature,),
                {
                    '__doc__': self.system_prompt or "Generic signature for agent optimization.",
                    '__annotations__': {
                        'query': str,
                        'response': str
                    },
                    'query': dspy.InputField(desc="The user's query or request"),
                    'response': dspy.OutputField(desc="The agent's response")
                }
            )
            return signature_class
        
        # Build signature from structured Pydantic BaseModel types using functional interface
        signature_fields = {}
        signature_annotations = {}
        
        # Add input fields from deps_type (Pydantic BaseModel)
        if self.deps_type is not None and hasattr(self.deps_type, 'model_fields'):
            # Pydantic model - extract fields and create DSPy InputFields
            for field_name, field_info in self.deps_type.model_fields.items():
                field_type = field_info.annotation
                field_desc = field_info.description or f"Input field: {field_name}"
                # For DSPy, convert complex types to str for compatibility
                if field_type in (str, int, float, bool):
                    signature_annotations[field_name] = field_type
                    signature_fields[field_name] = dspy.InputField(desc=field_desc)
                else:
                    signature_annotations[field_name] = str
                    signature_fields[field_name] = dspy.InputField(desc=field_desc)
        else:
            # Default input field
            signature_annotations['query'] = str
            signature_fields['query'] = dspy.InputField(desc="The user's query or request")
        
        # Add output fields from result_type (Pydantic BaseModel)
        if hasattr(self.result_type, 'model_fields'):
            # Pydantic model - extract fields and create DSPy OutputFields
            for field_name, field_info in self.result_type.model_fields.items():
                field_type = field_info.annotation
                field_desc = field_info.description or f"Output field: {field_name}"
                # For DSPy, convert complex types to str for compatibility
                # Also handle list types - convert to str
                if field_type in (str, int, float, bool):
                    signature_annotations[field_name] = field_type
                    signature_fields[field_name] = dspy.OutputField(desc=field_desc)
                else:
                    # Complex types (list, dict, etc.) become str for DSPy
                    signature_annotations[field_name] = str
                    signature_fields[field_name] = dspy.OutputField(desc=field_desc)
        else:
            # Fallback to generic response field
            signature_annotations['response'] = str
            signature_fields['response'] = dspy.OutputField(desc="The agent's response")
        
        # Create signature class dynamically using functional interface
        # This uses type(name, bases, dict) to create a class at runtime
        # The system_prompt becomes the class docstring (DSPy uses this for instructions)
        signature_class = type(
            f'{self.agent_name}Signature',
            (dspy.Signature,),
            {
                '__doc__': self.system_prompt or f'Structured signature for {self.agent_name}',
                '__annotations__': signature_annotations,
                **signature_fields
            }
        )
        
        return signature_class
    
    def get_active_config(self) -> Optional[Dict[str, Any]]:
        """
        Load the currently enabled configuration from the JSON file.
        
        Returns:
            The enabled configuration dict, or None if not found
        """
        import json
        
        if not self.config_file.exists():
            return None
        
        with open(self.config_file, 'r') as f:
            configs = json.load(f)
        
        for config in configs:
            if config.get('enabled', False):
                return config
        
        return None
    
    def get_active_model(self) -> Optional[str]:
        """
        Get the model from the currently enabled configuration.
        
        Returns:
            Model string, or None if no enabled config found
        """
        active_config = self.get_active_config()
        if active_config:
            return active_config.get('model')
        return None
    
    def get_active_system_prompt(self) -> Optional[str]:
        """
        Get the system prompt from the currently enabled configuration.
        
        Returns:
            System prompt string, or None if no enabled config found
        """
        active_config = self.get_active_config()
        if active_config:
            return active_config.get('system_prompt')
        return None
    
    def is_task_agent(self) -> bool:
        """
        Check if this is a task agent.

        Returns:
            True if agent_type is 'task', False otherwise
        """
        return self.agent_type == "task"

    def is_chat_agent(self) -> bool:
        """
        Check if this is a chat agent.

        Returns:
            True if agent_type is 'chat', False otherwise
        """
        return self.agent_type == "chat"

    def __repr__(self) -> str:
        """String representation of the agent metadata."""
        active_model = self.get_active_model() or "none"
        class_name = self.__class__.__name__
        return (
            f"{class_name}(name='{self.agent_name}', "
            f"type='{self.agent_type}', "
            f"models={self.models}, "
            f"active_model='{active_model}', "
            f"train={len(self.training_examples)}, "
            f"val={len(self.validation_examples)}, "
            f"test={len(self.test_examples)})"
        )


@dataclass(repr=False)
class TaskAgent(AgentMetadata):
    """
    Task Agent - specialized for completing specific tasks with structured outputs.
    
    Task agents are designed for single-turn interactions where the agent completes
    a specific task and returns a structured result. They REQUIRE a result_type to
    define the structure of their output.
    
    Use TaskAgent when:
    - You need structured, typed outputs
    - The agent performs a specific, well-defined task
    - You want type safety and validation on outputs
    
    Example:
        ```python
        from pydantic import BaseModel, Field
        from agent_foundry import TaskAgent
        
        class MathResult(BaseModel):
            answer: float = Field(description="The calculated result")
            explanation: str = Field(description="Step-by-step explanation")
        
        math_agent = TaskAgent(
            agent_name="math_solver",
            result_type=MathResult,
            models=["openai:gpt-4o"],
            system_prompt="You are a math tutor. Solve problems step by step.",
            tools=[add, subtract, multiply, divide]
        )
        ```
    
    Attributes:
        agent_name: Unique identifier for the agent
        result_type: Pydantic BaseModel defining the output structure (REQUIRED)
        models: List of models to use/optimize
        system_prompt: Default system prompt
        tools: List of tool functions the agent can use
        ... (see AgentMetadata for full list of attributes)
    """
    
    agent_type: Literal["task", "chat"] = field(default="task", init=False)
    
    def __post_init__(self):
        """Validate that result_type is provided for task agents."""
        # Set agent_type before calling parent's __post_init__
        object.__setattr__(self, 'agent_type', 'task')
        
        # Validate result_type is provided
        if self.result_type is None:
            raise ValueError(
                f"TaskAgent '{self.agent_name}' must have result_type defined. "
                f"Task agents require structured output types.\n"
                f"If you want an agent without structured output, use ChatAgent instead."
            )
        
        # Call parent's __post_init__
        super().__post_init__()


@dataclass(repr=False)
class ChatAgent(AgentMetadata):
    """
    Chat Agent - specialized for interactive conversational interactions.
    
    Chat agents are designed for multi-turn conversations with message history.
    They can optionally use structured outputs if result_type is provided, but
    it's not required.
    
    Use ChatAgent when:
    - You need conversational, back-and-forth interactions
    - Message history is important
    - You want more flexible, unstructured responses
    - You may or may not need structured outputs
    
    Example:
        ```python
        from agent_foundry import ChatAgent
        
        # Basic chat agent with unstructured responses
        support_agent = ChatAgent(
            agent_name="customer_support",
            models=["openai:gpt-4o"],
            system_prompt="You are a friendly customer support agent.",
            tools=[search_knowledge_base, create_ticket]
        )
        
        # Chat agent with structured responses (optional)
        from pydantic import BaseModel, Field
        
        class SupportResponse(BaseModel):
            message: str = Field(description="Response to the customer")
            sentiment: str = Field(description="Customer sentiment: positive/negative/neutral")
        
        structured_support = ChatAgent(
            agent_name="structured_support",
            result_type=SupportResponse,  # Optional for chat agents
            models=["openai:gpt-4o"],
            system_prompt="You are a customer support agent."
        )
        ```
    
    Attributes:
        agent_name: Unique identifier for the agent
        models: List of models to use/optimize
        system_prompt: Default system prompt
        result_type: Optional Pydantic BaseModel for structured responses
        tools: List of tool functions the agent can use
        ... (see AgentMetadata for full list of attributes)
    """
    
    agent_type: Literal["task", "chat"] = field(default="chat", init=False)
    
    def __post_init__(self):
        """Initialize chat agent (result_type is optional)."""
        # Set agent_type before calling parent's __post_init__
        object.__setattr__(self, 'agent_type', 'chat')
        
        # Call parent's __post_init__ (which won't enforce result_type for chat)
        super().__post_init__()
