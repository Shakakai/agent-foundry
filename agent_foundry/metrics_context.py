"""
Utilities for extracting and using DSPy context data in metrics.

DSPy provides rich context information during evaluation including:
- LLM request/response traces
- Token usage and costs
- Timing information
- Model metadata
- Tool calls and intermediate steps
"""
from typing import Any, Dict, List, Optional
import time


class MetricsContext:
    """
    Container for metric context data from DSPy evaluation.

    This class extracts and provides structured access to:
    - LLM costs and token usage
    - Request/response timing
    - Model information
    - Execution traces
    - Tool calls
    """

    def __init__(
        self,
        trace: Any = None,
        pred: Any = None,
        pred_trace: Any = None,
        pred_name: Optional[str] = None
    ):
        """
        Initialize context from DSPy metric parameters.

        Args:
            trace: Full execution trace from DSPy
            pred: Prediction object
            pred_trace: Trace specific to the predictor
            pred_name: Name of the predictor being evaluated
        """
        self.trace = trace
        self.pred = pred
        self.pred_trace = pred_trace
        self.pred_name = pred_name

        # Extract context data
        self._extract_context()

    def _extract_context(self):
        """Extract context variables from DSPy objects."""
        # Initialize default values
        self.llm_calls: List[Dict[str, Any]] = []
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.estimated_cost = 0.0
        self.total_time_ms = 0.0
        self.tool_calls: List[Dict[str, Any]] = []
        self.model_name: Optional[str] = None

        # Extract from prediction object
        if self.pred is not None:
            self._extract_from_prediction()

        # Extract from trace
        if self.trace is not None:
            self._extract_from_trace()

        # Extract from predictor trace
        if self.pred_trace is not None:
            self._extract_from_pred_trace()

    def _extract_from_prediction(self):
        """Extract data from the prediction object."""
        # Check for common DSPy prediction attributes
        if hasattr(self.pred, '_completions'):
            # DSPy stores completion metadata here
            for completion in self.pred._completions:
                if hasattr(completion, 'usage'):
                    usage = completion.usage
                    self.prompt_tokens += getattr(usage, 'prompt_tokens', 0)
                    self.completion_tokens += getattr(usage, 'completion_tokens', 0)
                    self.total_tokens += getattr(usage, 'total_tokens', 0)

                if hasattr(completion, 'model'):
                    self.model_name = completion.model

        # Check for response metadata
        if hasattr(self.pred, '_response_metadata'):
            metadata = self.pred._response_metadata
            self.model_name = metadata.get('model', self.model_name)
            self.total_time_ms = metadata.get('total_time_ms', 0.0)

    def _extract_from_trace(self):
        """Extract data from the full execution trace."""
        if not self.trace:
            return

        # DSPy trace may contain LM call history
        if hasattr(self.trace, 'lm_calls'):
            for call in self.trace.lm_calls:
                call_info = {
                    'prompt': getattr(call, 'prompt', None),
                    'response': getattr(call, 'response', None),
                    'model': getattr(call, 'model', None),
                    'tokens': getattr(call, 'tokens', 0),
                    'cost': getattr(call, 'cost', 0.0),
                    'latency_ms': getattr(call, 'latency_ms', 0.0)
                }
                self.llm_calls.append(call_info)
                self.total_tokens += call_info['tokens']
                self.estimated_cost += call_info['cost']
                self.total_time_ms += call_info['latency_ms']

        # Extract tool calls if present
        if hasattr(self.trace, 'tool_calls'):
            for tool_call in self.trace.tool_calls:
                self.tool_calls.append({
                    'name': getattr(tool_call, 'name', 'unknown'),
                    'args': getattr(tool_call, 'args', {}),
                    'result': getattr(tool_call, 'result', None),
                    'duration_ms': getattr(tool_call, 'duration_ms', 0.0)
                })

    def _extract_from_pred_trace(self):
        """Extract data from the predictor-specific trace."""
        if not self.pred_trace:
            return

        # Predictor trace may have detailed step information
        if hasattr(self.pred_trace, 'steps'):
            for step in self.pred_trace.steps:
                if hasattr(step, 'tokens'):
                    self.total_tokens += step.tokens
                if hasattr(step, 'cost'):
                    self.estimated_cost += step.cost

    def get_llm_cost(self) -> float:
        """
        Get estimated LLM cost for this evaluation.

        Returns:
            Estimated cost in USD
        """
        return self.estimated_cost

    def get_total_tokens(self) -> int:
        """
        Get total tokens used (prompt + completion).

        Returns:
            Total token count
        """
        return self.total_tokens

    def get_latency_ms(self) -> float:
        """
        Get total latency in milliseconds.

        Returns:
            Total latency across all LLM calls
        """
        return self.total_time_ms

    def get_tool_call_count(self) -> int:
        """
        Get number of tool calls made.

        Returns:
            Count of tool invocations
        """
        return len(self.tool_calls)

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get model information.

        Returns:
            Dictionary with model metadata
        """
        return {
            'model_name': self.model_name,
            'total_tokens': self.total_tokens,
            'prompt_tokens': self.prompt_tokens,
            'completion_tokens': self.completion_tokens,
            'estimated_cost_usd': self.estimated_cost,
            'total_latency_ms': self.total_time_ms,
            'llm_calls': len(self.llm_calls),
            'tool_calls': len(self.tool_calls)
        }

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert context to dictionary for logging/debugging.

        Returns:
            Dictionary representation of all context data
        """
        return {
            'model_info': self.get_model_info(),
            'llm_calls': self.llm_calls,
            'tool_calls': self.tool_calls,
            'predictor_name': self.pred_name
        }


def extract_context(
    trace: Any = None,
    pred: Any = None,
    pred_trace: Any = None,
    pred_name: Optional[str] = None
) -> MetricsContext:
    """
    Extract context from DSPy metric parameters.

    This is a convenience function for creating MetricsContext objects.

    Args:
        trace: Full execution trace from DSPy
        pred: Prediction object
        pred_trace: Trace specific to the predictor
        pred_name: Name of the predictor being evaluated

    Returns:
        MetricsContext object with extracted data

    Example:
        def my_metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
            context = extract_context(trace, pred, pred_trace, pred_name)

            # Use context data
            if context.get_llm_cost() > 0.01:
                print("Warning: High cost evaluation")

            # Access timing info
            if context.get_latency_ms() > 5000:
                penalty = 0.1

            # Check tool usage
            if context.get_tool_call_count() == 0:
                print("No tools used")
    """
    return MetricsContext(trace=trace, pred=pred, pred_trace=pred_trace, pred_name=pred_name)


# Cost estimation (approximate, based on common model pricing)
MODEL_COSTS = {
    'gpt-4': {'prompt': 0.03 / 1000, 'completion': 0.06 / 1000},
    'gpt-4-turbo': {'prompt': 0.01 / 1000, 'completion': 0.03 / 1000},
    'gpt-4o': {'prompt': 0.0025 / 1000, 'completion': 0.01 / 1000},
    'gpt-4o-mini': {'prompt': 0.00015 / 1000, 'completion': 0.0006 / 1000},
    'gpt-3.5-turbo': {'prompt': 0.0005 / 1000, 'completion': 0.0015 / 1000},
    'claude-3-5-sonnet': {'prompt': 0.003 / 1000, 'completion': 0.015 / 1000},
    'claude-3-opus': {'prompt': 0.015 / 1000, 'completion': 0.075 / 1000},
}


def estimate_cost(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """
    Estimate cost based on token usage and model.

    Args:
        model_name: Name of the model (e.g., 'gpt-4o-mini')
        prompt_tokens: Number of prompt tokens
        completion_tokens: Number of completion tokens

    Returns:
        Estimated cost in USD
    """
    # Extract base model name (remove provider prefix)
    model_key = model_name.split(':')[-1] if ':' in model_name else model_name

    # Find matching cost structure
    costs = None
    for key, cost_info in MODEL_COSTS.items():
        if key in model_key.lower():
            costs = cost_info
            break

    if not costs:
        # Default to gpt-4o-mini pricing
        costs = MODEL_COSTS['gpt-4o-mini']

    prompt_cost = prompt_tokens * costs['prompt']
    completion_cost = completion_tokens * costs['completion']

    return prompt_cost + completion_cost
