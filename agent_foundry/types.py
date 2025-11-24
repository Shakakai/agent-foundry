"""
Standardized types for AgentFoundry.

This module provides common types used across the library for chat agents
and dataset management.
"""
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """
    Represents a single message in a conversation.
    
    This is compatible with pydantic-ai's message history format.
    """
    role: Literal["user", "assistant", "system"] = Field(
        description="The role of the message sender"
    )
    content: str = Field(
        description="The content of the message"
    )
    
    def __repr__(self) -> str:
        return f"ChatMessage(role={self.role!r}, content={self.content[:50]!r}...)"


class ConversationHistory(BaseModel):
    """
    Represents a conversation history consisting of multiple messages.
    
    Used for chat agents to maintain context across turns.
    """
    messages: List[ChatMessage] = Field(
        default_factory=list,
        description="List of messages in chronological order"
    )
    
    def add_message(self, role: Literal["user", "assistant", "system"], content: str) -> None:
        """Add a new message to the conversation history."""
        self.messages.append(ChatMessage(role=role, content=content))
    
    def add_user_message(self, content: str) -> None:
        """Convenience method to add a user message."""
        self.add_message("user", content)
    
    def add_assistant_message(self, content: str) -> None:
        """Convenience method to add an assistant message."""
        self.add_message("assistant", content)
    
    def add_system_message(self, content: str) -> None:
        """Convenience method to add a system message."""
        self.add_message("system", content)
    
    def to_pydantic_ai_format(self) -> List[dict]:
        """
        Convert to pydantic-ai's message history format.
        
        Returns:
            List of message dictionaries compatible with pydantic-ai
        """
        return [
            {"role": msg.role, "content": msg.content}
            for msg in self.messages
        ]
    
    def __repr__(self) -> str:
        return f"ConversationHistory(messages={len(self.messages)})"
    
    def __len__(self) -> int:
        return len(self.messages)


__all__ = [
    "ChatMessage",
    "ConversationHistory",
]

