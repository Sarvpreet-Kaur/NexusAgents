# agents/writer_agent.py
import os
import logging
from datetime import datetime
from typing import Dict, Any
from dotenv import load_dotenv
load_dotenv()

from common.base import BaseAgent
from Agents.validator import LLMValidator
from Agents.debugger import DebuggerAgent

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

class WriterAgent(BaseAgent):
    MAX_GENERATION_RETRIES = 3

    def __init__(self, llm_client, validator: LLMValidator, debugger: DebuggerAgent, base_output_dir: str = "./generated_code", auto_save: bool = True):
        self.llm = llm_client
        self.validator = validator
        self.debugger = debugger
        self.base_output_dir = base_output_dir
        self.auto_save = auto_save
        os.makedirs(self.base_output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        self.output_dir = os.path.join(self.base_output_dir, f"System_{timestamp}")
        os.makedirs(self.output_dir, exist_ok=True)

    def _component_prompt(self, name: str, details: Dict[str, Any], plan: Dict[str, Any]) -> str:
        inputs = details.get("inputs") or []
        outputs = details.get("outputs") or []
        deps = details.get("dependencies") or []
        desc = details.get("description") or ""
        # language option
        language = plan.get("language", "Python")
        if language.lower().startswith("python"):
            preface = "You are a Python code generation assistant. Produce ONLY valid, runnable Python code for one file."
            entry_req = "Provide def main(...): as entry point and bottom guard."
        else:
            preface = f"You are a {language} code generation assistant. Produce ONLY valid {language} code for one file."
            entry_req = "Provide a clear main/entrypoint function and bottom guard if applicable."

        return f"""
{preface}
DO NOT include any explanations, comments, markdown, or backticks — ONLY raw code.

Component Name: {name}
Description: {desc}
Inputs: {inputs}
Outputs: {outputs}
Dependencies: {deps}

REQUIREMENTS:
1. Output only {language} code.
2. Include necessary imports.
3. {entry_req}
4. Keep code self-contained and runnable.
""".strip()

    def _generate_raw(self, name: str, details: Dict[str, Any], plan: Dict[str, Any]) -> str:
        prompt = self._component_prompt(name, details, plan)
        for attempt in range(1, self.MAX_GENERATION_RETRIES + 1):
            logger.info("Generating code for %s (attempt %s)", name, attempt)
            try:
                llm_resp = self.llm.invoke(prompt)
                code = getattr(llm_resp, "content", None) or getattr(llm_resp, "text", None) or str(llm_resp)
                code = code.strip()

                if not code or len(code) < 10:
                    logger.warning("Empty or too-short code received for %s (attempt %s). Retrying...", name, attempt)
                    continue

                # strip fences
                if code.startswith("```"):
                    parts = code.split("\n")
                    if parts and parts[0].strip().startswith("```"):
                        parts = parts[1:]
                    if parts and parts[-1].strip().endswith("```"):
                        parts = parts[:-1]
                    code = "\n".join(parts).strip()

                return code
            except Exception as e:
                logger.exception("Error generating raw code for %s: %s", name, e)
        raise RuntimeError(f"Unable to generate initial valid code for {name}")

    def _save(self, name: str, code: str) -> str:
        filename = f"{name.lower().replace(' ', '_')}.py"
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(code)
        return path

    def generate_component(self, name: str, details: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
        raw_code = self._generate_raw(name, details, plan)
        fixed = self.debugger.debug_and_fix(component_name=name, code=raw_code, llm_client=self.llm)
        path = None
        if self.auto_save:
            path = self._save(name, fixed)
            logger.info("Saved component %s to %s", name, path)
        return {"name": name, "file": path, "code": fixed}

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        plan = payload.get("plan")
        if not plan or "components" not in plan:
            raise ValueError("WriterAgent.run requires 'plan' with 'components'.")
        components = plan["components"]
        results = {}
        for name, details in components.items():
            results[name] = self.generate_component(name, details, plan)
        return {"status": "success", "output_dir": self.output_dir, "files": results}
