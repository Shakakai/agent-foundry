#!/usr/bin/env python3
"""
Interactive CLI for running agents.

Usage:
    uv run python3 run_agent_cli.py <agent_name>
    make run-agent AGENT=<agent_name>

For chat agents, enters interactive chat mode with:
- Enter to submit message
- Shift+Enter to add newline
- Type 'exit', 'quit', or press Ctrl+C to end chat session
"""
import asyncio
import sys
import os
from typing import Optional

# Ensure .env is loaded (import agent_foundry to trigger .env loading)
import agent_foundry

from agent_foundry.agent_discovery import discover_agents
from agent_foundry.agent_runner import run_agent, run_chat_agent

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.patch_stdout import patch_stdout
    PROMPT_TOOLKIT_AVAILABLE = True
except ImportError:
    PROMPT_TOOLKIT_AVAILABLE = False


def print_header(text: str, char: str = "="):
    """Print a formatted header."""
    print(f"\n{char * 70}")
    print(f"{text}")
    print(f"{char * 70}\n")


def print_section(title: str, content: str):
    """Print a formatted section."""
    print(f"\n{title}:")
    print(f"  {content}")


def display_agent_info(agent_name: str, agent_metadata):
    """Display information about the agent."""
    print_header(f"Agent: {agent_name}")

    # Show agent type
    agent_type = "Chat Agent" if agent_metadata.is_chat_agent() else "Task Agent"
    print(f"🤖 Type: {agent_type}")

    print(f"\n📝 Description:")
    # Try to get description from docstring or system prompt
    system_prompt = agent_metadata.system_prompt
    if system_prompt:
        # Show first 200 chars of system prompt
        desc = system_prompt[:200] + "..." if len(system_prompt) > 200 else system_prompt
        print(f"  {desc}\n")

    print(f"🔧 Configuration:")
    print(f"  • Active model: {agent_metadata.get_active_model() or agent_metadata.default_model}")
    print(f"  • Available models: {', '.join(agent_metadata.models)}")
    print(f"  • Temperature: {agent_metadata.temperature}")

    if agent_metadata.tools:
        print(f"\n🛠️  Available Tools ({len(agent_metadata.tools)}):")
        for tool in agent_metadata.tools:
            tool_name = tool.__name__
            tool_doc = tool.__doc__ or "No description"
            # Get first line of docstring
            tool_desc = tool_doc.split('\n')[0].strip()
            print(f"  • {tool_name}: {tool_desc}")

    print(f"\n📊 Dataset Information:")
    print(f"  • Training examples: {len(agent_metadata.training_examples)}")
    print(f"  • Validation examples: {len(agent_metadata.validation_examples)}")
    print(f"  • Test examples: {len(agent_metadata.test_examples)}")


def get_user_input(prompt: str, default: Optional[str] = None, allow_empty: bool = False) -> str:
    """Get input from user with optional default."""
    if default:
        prompt_text = f"{prompt} [{default}]: "
    else:
        prompt_text = f"{prompt}: "
    
    while True:
        user_input = input(prompt_text).strip()
        
        if not user_input and default:
            return default
        
        if not user_input and not allow_empty:
            print("  ⚠️  Input cannot be empty. Please try again.")
            continue
        
        return user_input


def get_multiline_input(prompt: str) -> str:
    """Get multiline input from user."""
    print(f"\n{prompt}")
    print("  (Enter your text below. Press Ctrl+D (Unix) or Ctrl+Z (Windows) when done)")
    print("-" * 70)

    lines = []
    try:
        while True:
            line = input()
            lines.append(line)
    except EOFError:
        pass

    return '\n'.join(lines)


async def get_chat_input_async(session: Optional['PromptSession'] = None) -> str:
    """
    Get input for chat with Enter to submit (async version for prompt_toolkit).

    Args:
        session: PromptSession if prompt_toolkit is available

    Returns:
        User's message (empty string means exit)
    """
    if session and PROMPT_TOOLKIT_AVAILABLE:
        # Use prompt_toolkit's async prompt for advanced input handling
        try:
            message = await session.prompt_async("You: ", multiline=False)
            return message.strip()
        except (KeyboardInterrupt, EOFError):
            return ""
    else:
        # Fallback to simple input (run in executor to avoid blocking)
        try:
            loop = asyncio.get_event_loop()
            message = await loop.run_in_executor(None, lambda: input("You: "))
            return message.strip()
        except (KeyboardInterrupt, EOFError):
            return ""


async def run_chat_session(agent_metadata):
    """
    Run an interactive chat session with a chat agent.

    Args:
        agent_metadata: The chat agent metadata

    Returns:
        Exit code (0 for success, 1 for error)
    """
    print_header("💬 Interactive Chat Session", "=")
    print("Starting chat session...")
    print("Commands:")
    print("  • Type your message and press Enter to send")
    if PROMPT_TOOLKIT_AVAILABLE:
        print("  • Press Shift+Enter for newline (multiline messages)")
    print("  • Type 'exit' or 'quit' to end session")
    print("  • Press Ctrl+C to interrupt\n")

    # Initialize prompt session if available
    session = None
    if PROMPT_TOOLKIT_AVAILABLE:
        session = PromptSession()

    # Initialize message history
    message_history = []
    turn_count = 0

    try:
        while True:
            # Get user input
            user_message = await get_chat_input_async(session)

            # Check for exit commands
            if not user_message or user_message.lower() in ['exit', 'quit', 'bye']:
                print("\n👋 Ending chat session. Goodbye!\n")
                break

            turn_count += 1

            # Run the chat agent
            try:
                print("🤔 Thinking...\n")
                result = await run_chat_agent(
                    agent_metadata,
                    user_message,
                    message_history=message_history
                )

                # Display agent response
                if hasattr(result, 'data') and hasattr(result.data, 'response'):
                    # Structured response
                    print(f"Agent: {result.data.response}\n")

                    # Show calculation result if available
                    if hasattr(result.data, 'calculation_performed') and result.data.calculation_performed:
                        if hasattr(result.data, 'result') and result.data.result is not None:
                            print(f"  📊 Result: {result.data.result}\n")
                else:
                    # Plain text response
                    print(f"Agent: {result.output}\n")

                # Update message history
                message_history = result.all_messages()

            except KeyboardInterrupt:
                print("\n\n⏸️  Interrupted. Type 'exit' to quit or continue chatting.\n")
                continue
            except Exception as e:
                print(f"\n❌ Error: {e}\n")
                print("You can continue chatting or type 'exit' to quit.\n")
                continue

    except KeyboardInterrupt:
        print("\n\n👋 Chat session interrupted. Goodbye!\n")

    print(f"Chat session ended after {turn_count} turn(s).\n")
    return 0


async def run_agent_interactive(agent_name: str):
    """Run an agent interactively."""
    # Discover agents
    try:
        agents = discover_agents()
    except ValueError as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure to set required environment variables in your .env file:")
        print("  AGENT_MODULES=examples.agents")
        print("  AGENT_DATASETS_DIR=/path/to/datasets")
        print("  AGENT_PROMPTS_DIR=/path/to/prompts")
        return 1
    
    # Check if agent exists
    if agent_name not in agents:
        print(f"\n❌ Error: Agent '{agent_name}' not found.")
        print(f"\nAvailable agents: {', '.join(agents.keys())}")
        return 1
    
    agent_metadata = agents[agent_name]

    # Display agent information
    display_agent_info(agent_name, agent_metadata)

    # Check if this is a chat agent - if so, start chat session
    if agent_metadata.is_chat_agent():
        print("\n💡 This is a chat agent - starting interactive chat session...\n")
        return await run_chat_session(agent_metadata)

    # For task agents, continue with single-query mode
    # Get inputs from user
    print_header("Input", "─")
    
    print("What would you like the agent to do?")
    query = get_multiline_input("📝 Your query")
    
    if not query.strip():
        print("\n❌ Error: Query cannot be empty.")
        return 1
    
    # Optional context
    print("\n" + "─" * 70)
    add_context = get_user_input("Add additional context? (y/n)", default="n").lower()
    context = None
    if add_context in ['y', 'yes']:
        context = get_multiline_input("📎 Additional context")
    
    # Run the agent
    print_header("Running Agent...", "─")
    print("⏳ Processing your request...\n")
    
    try:
        result = await run_agent(agent_metadata, query, context=context)
        
        # Display results
        print_header("Result", "=")
        print(result.output)
        
        # Show tool usage if available
        if hasattr(result, '_all_messages') and result._all_messages:
            tool_calls = [msg for msg in result._all_messages if hasattr(msg, 'parts')]
            if tool_calls:
                print_header("Tool Usage", "─")
                for i, msg in enumerate(tool_calls, 1):
                    if hasattr(msg, 'parts'):
                        for part in msg.parts:
                            if hasattr(part, 'tool_name'):
                                print(f"  {i}. {part.tool_name}({part.args})")
        
        print_header("Complete ✓", "=")
        return 0
        
    except Exception as e:
        print_header("Error ✗", "=")
        print(f"❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: uv run python3 run_agent_cli.py <agent_name>")
        print("\nExample:")
        print("  uv run python3 run_agent_cli.py basic_agent")
        print("  make run-agent AGENT=basic_agent")
        return 1
    
    agent_name = sys.argv[1]
    
    # Check environment variables
    required_vars = ['AGENT_MODULES', 'AGENT_DATASETS_DIR', 'AGENT_PROMPTS_DIR']
    missing_vars = [var for var in required_vars if not os.environ.get(var)]
    
    if missing_vars:
        print("❌ Missing required environment variables:")
        for var in missing_vars:
            print(f"  • {var}")
        print("\nPlease set these in your .env file in the project root.")
        return 1
    
    # Run the interactive agent
    return asyncio.run(run_agent_interactive(agent_name))


if __name__ == "__main__":
    sys.exit(main())

