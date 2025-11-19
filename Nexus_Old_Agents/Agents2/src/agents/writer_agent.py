import json
import re
import os
import logging
from typing import Dict, List, Any, Optional
from packaging import version

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None

from src.utils.logger import setup_logger, log_execution_time
from src.utils.exceptions import LLMError, ValidationError


class WriterAgent:
    def __init__(self, gemini_api_key: Optional[str] = None, logger: Optional[logging.Logger] = None):
        self.logger = logger or setup_logger(self.__class__.__name__)
        self.llm_model = None

        if GEMINI_AVAILABLE and genai:
            try:
                if not gemini_api_key:
                    gemini_api_key = os.getenv("GOOGLE_API_KEY")
                if not gemini_api_key:
                    raise LLMError("GOOGLE_API_KEY not found in environment variables.")
                genai.configure(api_key=gemini_api_key)
                sdk_version = version.parse(getattr(genai, "__version__", "0.0.0"))
                model_name = "gemini-2.5-flash"
                self.llm_model = genai.GenerativeModel(model_name)
                self.logger.info(f"Initialized Gemini model for WriterAgent: {model_name} (SDK {sdk_version})")
            except Exception as e:
                self.logger.warning(f"Failed to initialize Gemini: {str(e)}. Using fallback templates.")
        else:
            self.logger.warning("google-generativeai not available. Using fallback templates.")

    def _retry_llm_call(self, prompt: str, max_retries: int = 2) -> str:
        if not self.llm_model:
            raise LLMError("LLM not available. Set GOOGLE_API_KEY to enable generation.")
        for attempt in range(max_retries + 1):
            try:
                response = self.llm_model.generate_content(prompt)
                if hasattr(response, "text") and response.text:
                    return response.text
                if hasattr(response, "candidates") and response.candidates:
                    part = response.candidates[0].content.parts
                    if part and hasattr(part[0], "text"):
                        return part[0].text
                raise ValueError("Empty or malformed Gemini response.")
            except Exception as e:
                if attempt == max_retries:
                    raise LLMError(f"LLM call failed after {max_retries + 1} attempts: {str(e)}")
                self.logger.warning(f"LLM call failed (attempt {attempt + 1}), retrying...")
                import time; time.sleep(2 ** attempt)

    def _generate_python_code(self, problem: Dict[str, Any], algo: Dict[str, Any],
                              arch: Dict[str, Any], libs: List[str]) -> Dict[str, str]:
        modules = {}
        try:
            components = arch.get("components", [])
            apis = arch.get("apis", [])

            if any("data" in c.get("name", "").lower() for c in components):
                modules["data_ingestion.py"] = self._generate_ingestion_template(libs)
            if any("model" in c.get("type", "").lower() for c in components):
                modules["model.py"] = self._generate_model_template(algo, libs)
            if any("cache" in c.get("type", "").lower() for c in components):
                modules["cache.py"] = self._generate_cache_template(libs)
            if any("api" in c.get("type", "").lower() for c in components):
                modules["api.py"] = self._generate_api_template(apis, libs)

            modules["main.py"] = self._generate_main_template(problem, libs)
            return {"module_files": modules, "requirements": self._generate_requirements(libs)}

        except Exception as e:
            self.logger.error(f"Python code generation failed: {e}")
            return {"module_files": {"main.py": "# Error generating code"}, "requirements": ""}

    def _generate_ingestion_template(self, libs: List[str]) -> str:
        return '''"""Data ingestion module."""
import logging, requests
from typing import Dict, Any
logger = logging.getLogger(__name__)

def fetch_data(source: str) -> Dict[str, Any]:
    """Fetch data from an API source."""
    try:
        logger.info(f"Fetching data from {source}")
        response = requests.get(source)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        logger.error(f"Failed to fetch data: {e}")
        return {}
'''

    def _generate_model_template(self, algo: Dict[str, Any], libs: List[str]) -> str:
        return '''"""Forecast model module."""
import logging, pandas as pd, numpy as np
logger = logging.getLogger(__name__)

class ForecastModel:
    def train(self, data: pd.DataFrame): pass
    def predict(self, input_data: Dict[str, Any]): return {}
'''

    def _generate_cache_template(self, libs: List[str]) -> str:
        return '''"""Cache module."""
import logging
from datetime import datetime, timedelta
logger = logging.getLogger(__name__)

class Cache:
    def __init__(self, ttl=3600):
        self.data = {}; self.ttl = ttl
    def get(self, key): return self.data.get(key, [None, None])[0]
    def set(self, key, value): self.data[key] = (value, datetime.now())
'''

    def _generate_api_template(self, apis: List[Dict[str, Any]], libs: List[str]) -> str:
        if "fastapi" in libs:
            return '''"""FastAPI module."""
from fastapi import FastAPI
app = FastAPI()

@app.get("/health")
def health(): return {"status": "ok"}
'''
        return '''"""Flask module."""
from flask import Flask, jsonify
app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health(): return jsonify({"status": "ok"})
'''

    def _generate_main_template(self, problem: Dict[str, Any], libs: List[str]) -> str:
        return '''"""Main entry point."""
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("Application started.")
    # Initialize and run modules here.

if __name__ == "__main__":
    main()
'''

    def _generate_requirements(self, libs: List[str]) -> str:
        base_versions = {
            "fastapi": ">=0.104.0", "flask": ">=3.0.0",
            "requests": ">=2.31.0", "pandas": ">=2.1.0",
            "numpy": ">=1.24.0", "redis": ">=5.0.0",
            "sqlalchemy": ">=2.0.0", "pydantic": ">=2.0.0",
            "uvicorn": ">=0.24.0"
        }
        reqs = []
        for lib in libs:
            name = lib.lower()
            reqs.append(f"{name}{base_versions.get(name, '')}")
        return "\n".join(sorted(set(reqs)))

    def _generate_java_stubs(self, arch: Dict[str, Any]) -> Dict[str, str]:
        comps = arch.get("components", [])
        return {
            f"{c.get('name','Module').title()}.java":
            f"// Java stub for {c.get('name','Module').title()}\npublic class {c.get('name','Module').title()} {{}}"
            for c in comps[:3]
        }

    def _generate_cpp_stubs(self, arch: Dict[str, Any]) -> Dict[str, str]:
        comps = arch.get("components", [])
        return {
            f"{c.get('name','module')}.h":
            f"// C++ stub for {c.get('name','module')}\nclass {c.get('name','module').title()} {{}};"
            for c in comps[:3]
        }

    def _generate_deployment_notes(self, arch: Dict[str, Any], libs: List[str]) -> str:
        deployment = arch.get("deployment_architecture", "monolithic")
        components = len(arch.get("components", []))
        return f"""# Deployment Notes
Deployment: {deployment}
Components: {components}
Libraries: {', '.join(libs)}
Run: python main.py
"""

    def _generate_test_stubs(self, arch: Dict[str, Any]) -> Dict[str, str]:
        return {
            "test_main.py": '''"""Test suite."""
def test_health_check(): assert True
def test_data_flow(): assert True
'''
        }

    @log_execution_time(setup_logger("WriterAgent"))
    def run(self, input_json: Dict[str, Any]) -> Dict[str, Any]:
        try:
            problem = input_json.get("problem_analysis", {})
            if not problem:
                raise ValidationError("Missing problem_analysis.")
            algo = input_json.get("algorithm_design", {})
            arch = input_json.get("system_architecture", {})
            libs = problem.get("recommended_libraries", ["fastapi", "requests", "pandas"])

            python = self._generate_python_code(problem, algo, arch, libs)
            java = {"module_files": self._generate_java_stubs(arch)}
            cpp = {"module_files": self._generate_cpp_stubs(arch)}
            deploy = self._generate_deployment_notes(arch, libs)
            tests = self._generate_test_stubs(arch)

            return {
                "code_outputs": {"python": python, "java": java, "cpp": cpp},
                "deployment_notes": deploy,
                "test_stubs": tests,
                "next_agent_instruction": "Send to ImproverAgent"
            }

        except Exception as e:
            self.logger.error(f"WriterAgent error: {e}")
            return {
                "error": str(e),
                "code_outputs": {"python": {}, "java": {}, "cpp": {}},
                "deployment_notes": "",
                "test_stubs": {},
                "next_agent_instruction": "Review and retry"
            }


def create_writer_node(agent: Optional[WriterAgent] = None) -> callable:
    if agent is None:
        agent = WriterAgent()
    def writer_node(state: Dict[str, Any]) -> Dict[str, Any]:
        reader_result = state.get("reader", {})
        state["writer"] = agent.run(reader_result)
        return state
    return writer_node


if __name__ == "__main__":
    api_key = os.getenv("GOOGLE_API_KEY")
    writer = WriterAgent(gemini_api_key=api_key)
    example_input = {
        "problem_analysis": {
            "problem_statement": "As a developer, build a weather forecasting application that provides 7-day and hourly data using caching for speed and a REST API for access. The system should emphasize accuracy and handle large datasets efficiently.",
            "recommended_libraries": ["fastapi", "pandas", "requests", "redis"]
        },
        "algorithm_design": {"optimized": {"pseudocode": "1. Fetch data\n2. Process\n3. Cache results"}},
        "system_architecture": {
            "components": [
                {"name": "data_ingestor", "type": "service"},
                {"name": "forecast_model", "type": "model"},
                {"name": "cache_layer", "type": "cache"},
                {"name": "api_service", "type": "api"}
            ],
            "apis": [{"name": "get_forecast", "method": "GET", "endpoint": "/forecast"}],
            "deployment_architecture": "microservices"
        }
    }
    print("=" * 60)
    print("WriterAgent Demo")
    print("=" * 60)
    print(json.dumps(writer.run(example_input), indent=2))
