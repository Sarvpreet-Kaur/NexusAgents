"""Custom exceptions for agent operations."""

from typing import Optional


class AgentError(Exception):
    """Base exception for agent-related errors."""
    
    def __init__(self, message: str, error_code: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.error_code = error_code


class ValidationError(AgentError):
    """Raised when validation fails."""
    pass


class LLMError(AgentError):
    """Raised when LLM API calls fail."""
    pass


class EmbeddingError(AgentError):
    """Raised when embedding generation fails."""
    pass


class JSONParseError(AgentError):
    """Raised when JSON parsing fails."""
    pass


