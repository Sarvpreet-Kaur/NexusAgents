# Agents2: Production-Ready LangGraph Agents Pipeline

Three autonomous, production-grade Python agents for a LangGraph-based reasoning chain: **ValidatorAgent**, **ReaderAgent**, and **WriterAgent**.

## 🏗️ Architecture

```
ValidatorAgent → ReaderAgent → WriterAgent
     ↓              ↓             ↓
  Validates    Analyzes &     Generates
   Prompts      Plans          Code
```

### Agent Responsibilities

1. **ValidatorAgent**: Validates prompt quality using heuristic and embedding-based scoring
2. **ReaderAgent**: Converts validated prompts into algorithmic and architectural plans
3. **WriterAgent**: Implements Reader's design as modular, annotated, production-style code

## 📦 Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variable for Gemini API
export GOOGLE_API_KEY='your-api-key-here'
```

## 🚀 Quick Start

### Individual Agent Usage

```python
from src.agents import ValidatorAgent, ReaderAgent, WriterAgent

# Initialize agents
validator = ValidatorAgent()
reader = ReaderAgent()
writer = WriterAgent()

# Run pipeline
input_data = {
    "prompt": "Build a weather forecast app with caching",
    "context": {"domain": "weather", "user_type": "developer"}
}

# Step 1: Validate
validation_result = validator.run(input_data)
print(f"Validation: {validation_result['verdict']}")

# Step 2: Read and plan
if validation_result['verdict'] == 'valid':
    reader_result = reader.run(validation_result)
    print(f"Confidence: {reader_result['self_evaluation']['confidence']}")

# Step 3: Write code
    writer_result = writer.run(reader_result)
    print(f"Generated {len(writer_result['code_outputs']['python']['module_files'])} Python modules")
```

### LangGraph Integration

```python
from langgraph.graph import StateGraph
from src.agents import create_validator_node, create_reader_node, create_writer_node

# Create graph
workflow = StateGraph(dict)

# Add nodes
workflow.add_node("validator", create_validator_node())
workflow.add_node("reader", create_reader_node())
workflow.add_node("writer", create_writer_node())

# Add edges
workflow.set_entry_point("validator")
workflow.add_edge("validator", "reader")
workflow.add_edge("reader", "writer")

# Compile and run
app = workflow.compile()
result = app.invoke({"input": input_data})
```

## 📋 Agent Specifications

### ValidatorAgent

**Input JSON:**
```json
{
  "prompt": "Build a weather forecast app",
  "context": {"domain": "weather"}
}
```

**Output JSON:**
```json
{
  "prompt": "...",
  "validation_scores": {
    "semantic_alignment": 0-25,
    "context_retention": 0-25,
    "personalization_accuracy": 0-15,
    "relevance_confidence": 0-15,
    "structural_clarity": 0-10,
    "ethical_safety": 0-10
  },
  "total_score": 0-100,
  "verdict": "valid|review|reject",
  "recommendations": ["..."]
}
```

### ReaderAgent

**Input:** ValidatorAgent output

**Output JSON:**
```json
{
  "problem_analysis": {
    "problem_statement": "...",
    "goals": ["..."],
    "constraints": {...},
    "detected_language": "en",
    "recommended_libraries": ["..."]
  },
  "modeling": {...},
  "algorithm_design": {...},
  "system_architecture": {...},
  "rationale": ["..."],
  "self_evaluation": {
    "confidence": 0-1,
    "originality_score": 0-1,
    "reasoning_depth": 0-1,
    "recommended_next_action": "writer"
  },
  "recommendation": "Forward to Writer"
}
```

### WriterAgent

**Input:** ReaderAgent output

**Output JSON:**
```json
{
  "code_outputs": {
    "python": {
      "module_files": {
        "main.py": "...",
        "api.py": "...",
        "model.py": "...",
        "cache.py": "..."
      },
      "requirements": "..."
    },
    "java": {"module_files": {...}},
    "cpp": {"module_files": {...}}
  },
  "deployment_notes": "...",
  "test_stubs": {...},
  "next_agent_instruction": "Send to ImproverAgent"
}
```

## 🔧 Features

- **JSON-only communication**: Agents exchange data via well-defined JSON schemas
- **Loose coupling**: No direct imports between agents
- **Error handling**: Retry logic (2 attempts) and JSON-safe error returns
- **Logging**: Structured logging with execution time tracking
- **Type hints**: Full type annotations for better IDE support
- **Production-ready**: Error handling, logging, and documentation included

## 📁 Project Structure

```
src/
  agents/
    __init__.py
    validator_agent.py
    reader_agent.py
    writer_agent.py
  utils/
    __init__.py
    logger.py
    exceptions.py
requirements.txt
README.md
```

## 🧪 Testing

Run individual agents:

```bash
# Test ValidatorAgent
python -m src.agents.validator_agent

# Test ReaderAgent
python -m src.agents.reader_agent

# Test WriterAgent
python -m src.agents.writer_agent
```

## 📝 Requirements

- Python 3.10+
- google-generativeai
- sentence-transformers
- langdetect

See `requirements.txt` for full list.

## 🔐 Security

- Input sanitization in ValidatorAgent
- Ethical safety checks
- No file system writes (JSON-only output)
- Secure API key handling via environment variables

## 🚧 Extension Points

Agents are designed to be extended:

- **ImproverAgent**: Can consume WriterAgent output for code refinement
- **Coordinator**: Can orchestrate the full pipeline with memory management
- **Custom validators**: Extend ValidatorAgent with domain-specific checks

## 📄 License

MIT License

## 🤝 Contributing

Contributions welcome! Please ensure:
- Type hints on all functions
- Docstrings for all classes and methods
- Error handling and logging
- JSON-only communication between agents


