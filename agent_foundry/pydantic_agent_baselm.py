"""
A small wrapper that lets you call a pydantic-ai Agent through a dspy.BaseLM-like interface.

Notes:
- Adjust imports if your package layout differs (e.g. `from pydantic_ai.agent import Agent`
  if you have a different installed package name).
- dspy's BaseLM API differs between versions. This wrapper implements a minimal
  surface: `agenerate(prompts: Sequence[str]) -> List[str]` (async) and `generate(prompt: str) -> str` (sync).
  If your dspy version expects different method names, adapt accordingly (e.g. `generate`, `embed`, etc).
- The wrapper creates a fresh Agent for each request. If you want to reuse a single Agent
  instance (and your Agent is safe to reuse), change the construction logic.
"""

from typing import Iterable, List, Optional, Any, Dict, Sequence
import asyncio

# Try to import the real classes. Change these imports to match your environment.
try:
    from dspy import BaseLM  # type: ignore
except Exception:  # pragma: no cover - keep this import optional in examples
    # Minimal fallback BaseLM protocol for type checking and examples.
    class BaseLM:  # pragma: no cover
        pass

# Import your pydantic Agent class. Adjust path if necessary.
from pydantic_ai import Agent


class PydanticAgentBaseLM(BaseLM):
    """
    A dspy.BaseLM-compatible wrapper that delegates prompts to a pydantic-ai Agent.

    Basic behavior:
      - For each prompt, construct an Agent(model) and call agent.run(prompt).
      - Exposes asynchronous batched interface agenerate(prompts) -> List[str]
      - Exposes synchronous convenience wrapper generate(prompt) -> str

    Parameters:
      model: the model string to pass to Agent(), e.g. "openai:gpt-4o"
      agent_cls: Agent class (default imported Agent)
      agent_kwargs: extra kwargs forwarded to Agent(...) constructor
      reuse_agent: if True, create one Agent and reuse it for every call (only do this
                   if the Agent implementation is safe to reuse across runs).
    """

    def __init__(
        self,
        model: str,
        *,
        agent_cls=Agent,
        agent_kwargs: Optional[Dict[str, Any]] = None,
        reuse_agent: bool = False,
    ):
        self.model = model
        self.agent_cls = agent_cls
        self.agent_kwargs = agent_kwargs or {}
        self.reuse_agent = reuse_agent
        self._agent_instance = None
        if reuse_agent:
            # create a single agent to reuse
            self._agent_instance = self.agent_cls(self.model, **self.agent_kwargs)

    async def _run_single(self, prompt: str, **run_kwargs) -> str:
        """
        Run a single prompt through an Agent instance and return a text response.
        If the Agent returns a structured object, this tries to extract a string sensibly.
        """
        if self.reuse_agent and self._agent_instance is not None:
            agent = self._agent_instance
        else:
            agent = self.agent_cls(self.model, **self.agent_kwargs)

        # The Agent.run() call is async in the example provided by the user.
        # If your Agent provides different call signatures (e.g. agent.run_sync),
        # add a branch here to use it.
        result = await agent.run(prompt, **run_kwargs)

        # result can be a plain string or a Pydantic model / structured output.
        if isinstance(result, str):
            return result
        # Some Agents return dataclasses/BaseModel or objects with .text or .content.
        text = getattr(result, "text", None) or getattr(result, "content", None)
        if isinstance(text, str):
            return text
        # fallback to str()
        return str(result)

    async def agenerate(
        self, prompts: Sequence[str], **run_kwargs
    ) -> List[str]:
        """
        Asynchronously generate model outputs for a batch of prompts.
        Returns a list of strings in the same order.
        """
        # Run prompts concurrently to maximize throughput
        tasks = [asyncio.create_task(self._run_single(p, **run_kwargs)) for p in prompts]
        results = await asyncio.gather(*tasks)
        return results

    def generate(self, prompt: str, **run_kwargs) -> str:
        """
        Synchronous convenience wrapper. Runs the async pipeline and returns the first result.
        Note: this uses asyncio.run(), which cannot be used if there's already an active event loop.
        If you run inside an existing event loop (e.g. in FastAPI/uvicorn or a notebook), use agenerate instead.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We're already inside an event loop - run agenerate in a new task and wait.
            # This is a best-effort workaround; prefer using agenerate directly.
            coro = self.agenerate([prompt], **run_kwargs)
            # In many frameworks you should never block; instead expose an async API.
            # For simple sync tests, use: asyncio.get_event_loop().run_until_complete(coro)
            return asyncio.run(coro)[0]  # type: ignore
        else:
            return asyncio.run(self.agenerate([prompt], **run_kwargs))[0]

