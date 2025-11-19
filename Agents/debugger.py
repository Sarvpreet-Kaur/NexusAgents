# agents/debugger_agent.py
import ast
import subprocess
import tempfile
import os
import logging
from typing import Dict, Any
from dotenv import load_dotenv
load_dotenv()

from common.base import BaseAgent

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

class DebuggerAgent(BaseAgent):
    MAX_FIX_ATTEMPTS = 3
    RUN_TIMEOUT = 4

    def _syntax_check(self, code: str):
        try:
            ast.parse(code)
            return None
        except SyntaxError as e:
            return f"SyntaxError: {e.msg} @ line {e.lineno}, col {e.offset}"

    def _run_sandbox(self, code: str):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write(code)
            tmp_path = tmp.name
        try:
            proc = subprocess.run(["python3", tmp_path], capture_output=True, text=True, timeout=self.RUN_TIMEOUT)
            if proc.returncode != 0:
                return proc.stderr.strip() or proc.stdout.strip()
            return None
        except Exception as e:
            return str(e)
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass

    def _fix_prompt(self, name: str, code: str, error: str) -> str:
        return f"""
The following code for component '{name}' failed with an error.

Error:
{error}

Fix ONLY what is necessary. Do NOT rewrite everything.

Return the FULL corrected code with NO explanation.

Code:
{code}
""".strip()

    def _attempt_fix(self, name: str, code: str, error: str, llm_client):
        prompt = self._fix_prompt(name, code, error)
        resp = llm_client.invoke(prompt)
        fixed = getattr(resp, "content", None) or getattr(resp, "text", None) or str(resp)
        return fixed.strip()

    def debug_and_fix(self, component_name: str, code: str, llm_client) -> str:
        current = code
        for attempt in range(1, self.MAX_FIX_ATTEMPTS + 1):
            syntax_err = self._syntax_check(current)
            if syntax_err:
                logger.warning("Syntax error in %s: %s", component_name, syntax_err)
                current = self._attempt_fix(component_name, current, syntax_err, llm_client)
                continue
            runtime_err = self._run_sandbox(current)
            if runtime_err:
                logger.warning("Runtime error in %s: %s", component_name, runtime_err)
                current = self._attempt_fix(component_name, current, runtime_err, llm_client)
                continue
            logger.info("Component %s passed checks.", component_name)
            return current
        logger.error("Max fix attempts exceeded for %s. Returning last version.", component_name)
        return current

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok"}
