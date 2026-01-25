# Agents Nexus 🚀  
**A Modular Multi-Agent System for Autonomous Code Generation using Groq LLM**

---

## 📌 Overview

**Agents Nexus** is a production-grade, modular **multi-agent architecture** designed to autonomously transform natural-language instructions into **validated, executable source code**.

The system is composed of **independent, specialized agents** that collaborate through a controlled orchestration layer. Each agent performs a single responsibility—planning, validation, code generation, debugging, and learning—while all intelligence is powered by **Groq-hosted Large Language Models (LLMs)** such as **`llama-3.3-70b-versatile`**.

This repository demonstrates how **decoupled agents** can work together sequentially to achieve complex reasoning, planning, execution, and self-correction without human intervention.

---

## ❓ Problem Statement

Modern LLMs are powerful but unreliable when used directly for:

- Complex multi-step reasoning  
- Structured system planning  
- Safe and deterministic code generation  
- Validation and error correction  
- Long-term learning and memory  

A single LLM call often results in:

- Invalid or partial code  
- Hallucinated structures  
- Unsafe or unvalidated outputs  
- No feedback loop for improvement  

**Agents Nexus solves this by decomposing the problem into autonomous agents**, each responsible for one stage of intelligence, with strict validation and a continuous learning loop.

---

## ✅ Solution Approach

Agents Nexus applies a **pipeline-based multi-agent architecture**:

1. Each agent has a **single, well-defined responsibility**
2. Agents communicate using **structured data** (JSON, code, validation reports)
3. Failures are isolated and corrected automatically
4. Memory (RAG) enables continuous system improvement
5. Groq LLM provides ultra-low-latency inference for real-time orchestration

---

## 🧠 Architecture Overview

### High-Level Execution Flow
User Prompt <br>
    ↓ <br>
Dynamic Prompt Agent <br>
    ↓ <br>
Validator Agent <br>
    ↓ <br>
Reader Agent (Planner) <br>
    ↓ <br>
Writer Agent <br>
    ↓ <br>
Debugger Agent <br>
    ↓ <br>
Improver Agent (Memory / RAG) <br>
    ↓ <br>
Final Executable Code <br>


---

## 🧩 Agents and Responsibilities

### 1. Dynamic Prompt Agent
- Enhances the raw user prompt
- Injects historical memory and prior insights using RAG
- Produces a context-aware instruction for planning

---

### 2. Validator Agent
- Performs safety and compliance checks
- Enforces strict JSON structure
- Prevents unsafe or malformed inputs
- Acts as the system’s quality gate

---

### 3. Reader Agent (Planner)
- Converts the validated prompt into a **strict JSON architecture**
- Defines:
  - Framework (LangGraph / CrewAI / AutoGen)
  - Programming language
  - Components
  - Inputs, outputs, and dependencies
- Guarantees deterministic structure for execution

---

### 4. Writer Agent
- Generates source code for each planned component
- Uses Groq LLM for fast code synthesis
- Produces clean, standalone files
- Saves output to a versioned directory

---

### 5. Debugger Agent
- Parses and runs generated code
- Detects syntax and runtime errors
- Automatically requests fixes from the LLM
- Ensures final code is executable

---

### 6. Improver Agent
- Analyzes plan vs. code alignment
- Extracts lessons, failures, and patterns
- Stores corrective insights into RAG memory
- Enables continuous system improvement

---

### 7. Orchestrator
- Coordinates agent execution order
- Passes outputs between agents
- Handles failures gracefully
- Acts as the system’s control plane

---

## ⚙️ Groq LLM Integration

Agents Nexus integrates with **Groq’s ultra-fast inference API** using a custom `LLMClient`.

### Supported Models (Examples)
- `llama-3.3-70b-versatile`
- `qwen3-32b`
- `openai/gpt-oss-120b`

### Why Groq?
- Extremely low latency
- High throughput
- Stable, JSON-friendly generation
- Ideal for multi-agent pipelines

---

## 📁 Project Structure

common/ <br>
├── base.py <br>
├── llm_client.py <br>
└── rag_manager.py <br>
<br>
agents/ <br>
├── dynamic_prompt.py <br>
├── validator.py <br>
├── reader_agent.py <br>
├── writer_agent.py <br>
├── debugger_agent.py <br>
└── improver_agent.py <br>
<br>
pipeline/<br>
└── orchestrator.py<br>
<br>
main.py<br>


---

## ▶️ Getting Started

### 1. Install Dependencies
```bash
pip install groq-python
```
### 2. Set Environment Variables
```bash
export GROQ_API_KEY="your_api_key"
export GROQ_MODEL="llama-3.3-70b-versatile"
```


### 3. Run the System
```bash
python main.py
```

### 4. Example Prompt
```bash
Generate a Python program that prints Hello World
```


The generated code will be:
- Printed to the console
- Saved inside generated_code/System_<timestamp>/

## 🔐 Safety & Reliability

- Strict JSON enforcement
- Multi-stage validation
- Automatic error recovery
- Isolation of failures per agent
- No direct execution of unsafe instructions

## 🚀 Key Features

✔ Independent, decoupled agents <br>
✔ Deterministic planning via JSON <br>
✔ Self-correcting code generation <br>
✔ Memory-driven continuous learning <br>
✔ Groq-powered ultra-fast inference <br>
✔ Production-ready architecture <br>

 ## 🧪 Current Limitations

- Debugger currently supports Python runtime only
- Multi-language execution support can be extended
- RAG storage is in-memory (pluggable)

## 🔮 Future Enhancements

- C++ / JavaScript runtime debugging
- Persistent vector database integration
- Parallel agent execution
- Web UI and API interface
- Agent self-optimization metrics

## 📄 License

MIT License

## 🤝 Contributing

Contributions are welcome.
Please open an issue or submit a pull request with improvements, new agents, or runtime extensions.

## 📬 Contact

If you’re interested in multi-agent systems, LLM orchestration, or Groq-powered AI infrastructure, feel free to connect.
Agents Nexus — where independent AI agents collaborate to build real software.


---
