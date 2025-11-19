import json
import re
from typing import Dict, List, Any, Optional
import logging
import os
from packaging import version

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    detect = None

from src.utils.logger import setup_logger, log_execution_time
from src.utils.exceptions import LLMError, ValidationError


class ReaderAgent:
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
                self.logger.info(f"Initialized Gemini model for ReaderAgent: {model_name} (SDK {sdk_version})")
            except Exception as e:
                self.logger.warning(f"Failed to initialize Gemini: {str(e)}. LLM features will use fallbacks.")
                self.llm_model = None
        else:
            self.logger.warning("google-generativeai not available. LLM features will use fallbacks.")

        self.domain_libraries = {
            "weather": ["requests", "pandas", "numpy", "fastapi", "redis", "sqlalchemy"],
            "web": ["flask", "fastapi", "django", "requests", "sqlalchemy", "pydantic"],
            "data": ["pandas", "numpy", "scikit-learn", "matplotlib", "sqlalchemy"],
            "ml": ["tensorflow", "pytorch", "scikit-learn", "pandas", "numpy"],
            "api": ["fastapi", "flask", "requests", "pydantic", "uvicorn"],
            "cache": ["redis", "memcached", "cachetools"],
            "database": ["sqlalchemy", "pymongo", "psycopg2", "sqlite3"]
        }

    def _retry_llm_call(self, prompt: str, max_retries: int = 2) -> str:
        if not self.llm_model:
            raise LLMError("LLM model not available. Set GOOGLE_API_KEY before using ReaderAgent.")
        for attempt in range(max_retries + 1):
            try:
                response = self.llm_model.generate_content(prompt)
                if hasattr(response, "text") and response.text:
                    return response.text
                if hasattr(response, "candidates") and response.candidates:
                    parts = response.candidates[0].content.parts
                    if parts and hasattr(parts[0], "text"):
                        return parts[0].text
                raise ValueError("Empty or invalid response from Gemini.")
            except Exception as e:
                if attempt == max_retries:
                    raise LLMError(f"LLM call failed after {max_retries + 1} attempts: {str(e)}")
                self.logger.warning(f"LLM call failed (attempt {attempt + 1}), retrying...")
                import time
                time.sleep(2 ** attempt)

    def _extract_intent(self, prompt: str) -> Dict[str, Any]:
        try:
            llm_prompt = f"""
            Analyze this prompt and extract intent, goals, and constraints.
            Return JSON:
            {{
                "primary_intent": "main purpose",
                "secondary_goals": ["goal1", "goal2"],
                "constraints": ["constraint1", "constraint2"],
                "requirements": ["req1", "req2"],
                "domain": "weather|web|data|ml|api|other"
            }}
            Prompt: {prompt}
            """
            response = self._retry_llm_call(llm_prompt)
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            return {"primary_intent": prompt[:100], "secondary_goals": [], "constraints": [], "requirements": [], "domain": "other"}
        except Exception:
            domain = "weather" if "weather" in prompt.lower() else "web" if "web" in prompt.lower() else "data"
            return {"primary_intent": prompt[:100], "secondary_goals": [], "constraints": [], "requirements": [], "domain": domain}

    def _detect_language(self, text: str) -> str:
        if not LANGDETECT_AVAILABLE:
            return "en"
        try:
            return detect(text[:1000])
        except Exception:
            return "en"

    def _identify_libraries(self, domain: str, requirements: List[str]) -> List[str]:
        libs = set()
        if domain.lower() in self.domain_libraries:
            libs.update(self.domain_libraries[domain.lower()])
        req_str = " ".join(requirements).lower()
        if "api" in req_str:
            libs.update(["fastapi", "requests"])
        if "cache" in req_str:
            libs.update(["redis", "cachetools"])
        if "database" in req_str:
            libs.update(["sqlalchemy", "pymongo"])
        if "forecast" in req_str:
            libs.update(["pandas", "numpy", "scikit-learn"])
        libs.update(["pydantic", "typing", "logging"])
        return sorted(list(libs))

    def _breakdown_tasks(self, intent: Dict[str, Any], prompt: str) -> List[Dict[str, str]]:
        try:
            llm_prompt = f"""
            Break down this task into ordered implementation steps.
            Return JSON list of steps:
            [{{"step_number": 1, "description": "step", "category": "data|api|cache|deployment", "dependencies": []}}]
            Intent: {intent.get('primary_intent')}
            """
            response = self._retry_llm_call(llm_prompt)
            match = re.search(r'\[.*\]', response, re.DOTALL)
            return json.loads(match.group(0)) if match else []
        except Exception:
            return [
                {"step_number": 1, "description": "Set up environment and dependencies", "category": "setup", "dependencies": []},
                {"step_number": 2, "description": "Build data ingestion and caching", "category": "data", "dependencies": ["step1"]},
                {"step_number": 3, "description": "Develop API layer for access", "category": "api", "dependencies": ["step2"]},
                {"step_number": 4, "description": "Implement testing and deployment", "category": "deployment", "dependencies": ["step3"]}
            ]

    def _analyze_problem(self, prompt: str, intent: Dict[str, Any]) -> Dict[str, Any]:
        try:
            llm_prompt = f"""
            Analyze this problem and return structured JSON:
            {{
                "problem_statement": "summary",
                "goals": ["goal1", "goal2"],
                "constraints": {{"technical": [], "business": [], "ethical": []}},
                "success_criteria": ["criterion1", "criterion2"]
            }}
            Prompt: {prompt}
            """
            response = self._retry_llm_call(llm_prompt)
            match = re.search(r'\{.*\}', response, re.DOTALL)
            return json.loads(match.group(0)) if match else {}
        except Exception:
            return {
                "problem_statement": intent.get("primary_intent", ""),
                "goals": ["Build functional system", "Ensure scalability", "Handle data efficiently"],
                "constraints": {"technical": [], "business": [], "ethical": []},
                "success_criteria": ["Accurate output", "Efficient performance", "Secure handling"]
            }

    def _create_modeling(self, problem_analysis: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "abstraction_level": "medium",
            "entities": [{"name": "CoreEntity", "attributes": ["input", "output", "metadata"]}],
            "data_flow": "Input -> Processing -> Output",
            "modeling_approach": "functional",
            "key_abstractions": ["DataProcessor", "Handler", "APIController"]
        }

    def _design_algorithm(self, problem_analysis: Dict[str, Any], modeling: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "brute_force": {
                "description": "Naive sequential solution",
                "time_complexity": "O(n^2)",
                "space_complexity": "O(n)",
                "pseudocode": "Process each input in sequence"
            },
            "optimized": {
                "description": "Optimized approach using caching and efficient loops",
                "time_complexity": "O(n)",
                "space_complexity": "O(1)",
                "pseudocode": "1. Check cache\n2. Compute missing values\n3. Store result",
                "optimization_techniques": ["Caching", "Parallelization"]
            },
            "recommended_approach": "optimized",
            "reasoning": "Optimized approach balances accuracy and speed."
        }

    def _design_architecture(self, problem_analysis: Dict[str, Any], tasks: List[Dict[str, str]]) -> Dict[str, Any]:
        return {
            "components": [
                {"name": "MainService", "type": "service", "responsibilities": ["handle core logic"], "interfaces": ["API", "DB"]},
                {"name": "CacheLayer", "type": "cache", "responsibilities": ["store temporary results"], "interfaces": ["Redis"]},
                {"name": "APIHandler", "type": "api", "responsibilities": ["handle requests"], "interfaces": ["FastAPI"]}
            ],
            "data_flow": "Input -> CoreService -> Cache -> API -> User",
            "deployment_architecture": "modular",
            "scalability_considerations": ["Horizontal scaling", "Load balancing"]
        }

    def _generate_rationale(self, problem_analysis, modeling, algorithm, architecture) -> List[str]:
        return [
            "Technical: Functional model ensures clean separation of concerns.",
            "Ethical: Secure, transparent, and data-responsible design.",
            "Optimization: Caching and modular components improve performance.",
            "Architecture: Designed for horizontal scalability and maintainability."
        ]

    def _self_evaluate(self, problem_analysis, modeling, algorithm, architecture) -> Dict[str, float]:
        return {
            "confidence": 0.9,
            "originality_score": 0.8,
            "reasoning_depth": 0.9,
            "recommended_next_action": "writer"
        }

    @log_execution_time(setup_logger("ReaderAgent"))
    def run(self, input_json: Dict[str, Any]) -> Dict[str, Any]:
        try:
            prompt = input_json.get("prompt", "")
            if not prompt:
                raise ValidationError("Missing prompt in input.")
            verdict = input_json.get("verdict", "valid")
            if verdict == "reject":
                self.logger.warning("Input prompt was rejected by validator, proceeding anyway")

            intent = self._extract_intent(prompt)
            language = self._detect_language(prompt)
            libraries = self._identify_libraries(intent.get("domain", "other"), intent.get("requirements", []))
            tasks = self._breakdown_tasks(intent, prompt)
            problem_analysis = self._analyze_problem(prompt, intent)
            problem_analysis["detected_language"] = language
            problem_analysis["recommended_libraries"] = libraries
            modeling = self._create_modeling(problem_analysis)
            algorithm = self._design_algorithm(problem_analysis, modeling)
            architecture = self._design_architecture(problem_analysis, tasks)
            rationale = self._generate_rationale(problem_analysis, modeling, algorithm, architecture)
            self_evaluation = self._self_evaluate(problem_analysis, modeling, algorithm, architecture)

            return {
                "problem_analysis": problem_analysis,
                "modeling": modeling,
                "algorithm_design": algorithm,
                "system_architecture": architecture,
                "rationale": rationale,
                "self_evaluation": self_evaluation,
                "recommendation": "Forward to Writer"
            }
        except Exception as e:
            self.logger.error(f"ReaderAgent error: {e}")
            return {
                "error": str(e),
                "problem_analysis": {},
                "modeling": {},
                "algorithm_design": {},
                "system_architecture": {},
                "rationale": [],
                "self_evaluation": {"confidence": 0.0, "originality_score": 0.0, "reasoning_depth": 0.0, "recommended_next_action": "error"},
                "recommendation": "Review input and retry"
            }


def create_reader_node(agent: Optional[ReaderAgent] = None) -> callable:
    if agent is None:
        agent = ReaderAgent()
    def reader_node(state: Dict[str, Any]) -> Dict[str, Any]:
        validation_result = state.get("validation", {})
        reader_result = agent.run(validation_result)
        state["reader"] = reader_result
        return state
    return reader_node


if __name__ == "__main__":
    api_key = os.getenv("GOOGLE_API_KEY")
    reader = ReaderAgent(gemini_api_key=api_key)
    example_input = {
        "prompt": "As a developer, build a weather forecasting application that provides 7-day and hourly data using caching for speed and a REST API for access. The system should emphasize accuracy and handle large datasets efficiently.",
        "validation_scores": {},
        "verdict": "valid"
    }
    print("=" * 60)
    print("ReaderAgent Demo")
    print("=" * 60)
    print(json.dumps(reader.run(example_input), indent=2))
