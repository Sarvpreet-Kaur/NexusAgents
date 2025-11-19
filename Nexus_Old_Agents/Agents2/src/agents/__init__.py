"""Agents package for LangGraph pipeline."""

# Lazy imports to avoid RuntimeWarning when running modules directly
# Import these when needed, not at package import time


def __getattr__(name: str):
    """Lazy import agents when accessed."""
    if name == "ValidatorAgent" or name == "create_validator_node":
        from src.agents.validator_agent import ValidatorAgent, create_validator_node
        if name == "ValidatorAgent":
            return ValidatorAgent
        return create_validator_node
    
    if name == "ReaderAgent" or name == "create_reader_node":
        from src.agents.reader_agent import ReaderAgent, create_reader_node
        if name == "ReaderAgent":
            return ReaderAgent
        return create_reader_node
    
    if name == "WriterAgent" or name == "create_writer_node":
        from src.agents.writer_agent import WriterAgent, create_writer_node
        if name == "WriterAgent":
            return WriterAgent
        return create_writer_node
    
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "ValidatorAgent",
    "ReaderAgent",
    "WriterAgent",
    "create_validator_node",
    "create_reader_node",
    "create_writer_node"
]

