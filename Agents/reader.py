# agents/reader_agent.py
import json
import logging
import time
from typing import Dict, Any, Optional
from dotenv import load_dotenv
load_dotenv()

from common.base import BaseAgent
from Agents.validator import LLMValidator  # local path

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "framework": {"type": "string"},
        "language": {"type": "string"},
        "llm": {"type": "string"},
        "embedding_model": {"type": "string"},
        "components": {"type": "object"},
        "termination_policy": {"type": "object"},
        "files": {"type": ["array", "null"]}
    },
    "required": ["framework", "language", "llm", "components"]
}

class ReaderAgent(BaseAgent):
    SUPPORTED_FRAMEWORKS = ["LangGraph", "CrewAI", "AutoGen"]
    SUPPORTED_LANGUAGES = ["Python", "JavaScript"]

    def __init__(self, llm_client, validator: LLMValidator, max_retries: int = 3, retry_delay: float = 0.8):
        self.llm = llm_client
        self.validator = validator
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _build_plan_prompt(self, enhanced_prompt: str, framework: Optional[str] = None, language: Optional[str] = None) -> str:
        framework = framework if framework in self.SUPPORTED_FRAMEWORKS else "LangGraph"
        language = language if language in self.SUPPORTED_LANGUAGES else "Python"

        # Strict JSON forcing prompt
        return f"""
You are the Reader Agent. Output ONLY a single valid JSON object (no markdown, no commentary).
Follow this exact shape but fill components based on the user objective.

User Objective:
{enhanced_prompt}

Return JSON exactly like this template (replace example components with real ones):
{{
  "framework": "{framework}",
  "language": "{language}",
  "llm": "llama-3.3-70b-versatile",
  "embedding_model": "default",
  "components": {{
    "ExampleComponent": {{
      "description": "replace with a real component description",
      "inputs": [],
      "outputs": [],
      "dependencies": []
    }}
  }},
  "termination_policy": {{
    "max_steps": 10,
    "rules": ["stop_when_done"]
  }},
  "files": null
}}
""".strip()

    def _parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(text)
        except Exception:
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start:end+1])
                except Exception:
                    return None
            return None

    def _normalize_components(self, components):
        if isinstance(components, dict):
            return components
        if isinstance(components, list):
            normalized = {}
            for c in components:
                name = c.get("name") if isinstance(c, dict) else None
                if name:
                    normalized[name] = {k: v for k, v in c.items() if k != "name"}
            return normalized
        return {}

    def plan_from_prompt(self, enhanced_prompt: str, framework: Optional[str] = None, language: Optional[str] = None, instruction: Optional[str] = None) -> Dict[str, Any]:
        prompt = self._build_plan_prompt(enhanced_prompt, framework, language)
        attempts = 0
        last_error = None
        while attempts < self.max_retries:
            attempts += 1
            logger.info("ReaderAgent attempt %s", attempts)
            try:
                llm_resp = self.llm.invoke(prompt)
                content = getattr(llm_resp, "content", None) or getattr(llm_resp, "text", None) or str(llm_resp)
                # strip fences
                if content.startswith("```"):
                    content = content.replace("```json", "").replace("```", "").strip()
                plan_candidate = self._parse_json(content)
                if plan_candidate is None:
                    last_error = "Invalid or non-JSON response."
                    logger.warning("JSON invalid, retrying...")
                    time.sleep(self.retry_delay)
                    continue
                if "components" in plan_candidate:
                    plan_candidate["components"] = self._normalize_components(plan_candidate["components"])
                plan_candidate.setdefault("framework", framework or "LangGraph")
                plan_candidate.setdefault("language", language or "Python")
                # quick schema check via validator (no LLM check)
                v_report = self.validator.validate_response(
                    response_text=json.dumps(plan_candidate),
                    expected_schema=PLAN_SCHEMA,
                    instruction=instruction or "Autonomous system plan generation",
                    require_json=True,
                    run_llm_check=False
                )
                if v_report.get("status") == "fail":
                    last_error = f"Schema invalid: {v_report.get('issues')}"
                    logger.warning("Schema validation failed, retrying...")
                    time.sleep(self.retry_delay)
                    continue
                logger.info("Architecture plan validated successfully.")
                return {"success": True, "plan": plan_candidate, "validation_report": v_report, "attempts": attempts, "error": None}
            except Exception as e:
                last_error = str(e)
                logger.exception("Exception during planning: %s", last_error)
                time.sleep(self.retry_delay)
                continue
        logger.error("Failed to generate a valid autonomous plan after retries.")
        return {"success": False, "plan": None, "validation_report": None, "attempts": attempts, "error": last_error or "unknown"}

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        enhanced_prompt = payload.get("validated_prompt") or payload.get("prompt") or ""
        framework = payload.get("framework")
        language = payload.get("language")
        instruction = payload.get("instruction")
        return self.plan_from_prompt(enhanced_prompt, framework=framework, language=language, instruction=instruction)
