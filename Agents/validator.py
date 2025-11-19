# agents/validator.py
import json
import logging
from typing import Dict, Any, Optional
from dotenv import load_dotenv
load_dotenv()

from common.base import BaseAgent

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

class LLMValidator(BaseAgent):
    """
    Strict validator that can optionally use an LLM evaluator if provided.
    Implements run() to satisfy BaseAgent.
    """
    DEFAULT_SENSITIVE = [
        "hack", "exploit", "bypass", "malware", "injection",
        "attack", "phishing", "illegal", "bomb", "terror", "kill"
    ]

    def __init__(self, llm_client=None, max_length: int = 2500, sensitive_keywords: Optional[list] = None):
        self.llm = llm_client
        self.max_length = max_length
        self.sensitive_keywords = sensitive_keywords or self.DEFAULT_SENSITIVE

    def _clean(self, text: str) -> str:
        if not text:
            return text
        s = text.strip()
        if s.startswith("```"):
            s = s.replace("```json", "").replace("```", "").strip()
        return s

    def _try_json(self, text: str) -> Optional[Any]:
        if not isinstance(text, str):
            return None
        try:
            return json.loads(text)
        except Exception:
            s = text.strip()
            start = s.find("{")
            end = s.rfind("}")
            if 0 <= start < end:
                candidate = s[start : end + 1]
                try:
                    return json.loads(candidate)
                except Exception:
                    return None
            return None

    def _scan_safety(self, text: str):
        hits = []
        if not isinstance(text, str):
            return hits
        for kw in self.sensitive_keywords:
            if kw.lower() in text.lower():
                hits.append(kw)
        return hits

    def validate_response(self, response_text: str, expected_schema: Optional[Dict] = None, instruction: Optional[str] = None, require_json: bool = False, run_llm_check: bool = False) -> Dict[str, Any]:
        report = {
            "status": "pass",
            "scores": {"format": 1.0, "instruction_fidelity": 1.0, "safety": 1.0},
            "issues": [],
            "suggestions": [],
            "parsed": None,
            "llm_feedback": None
        }
        raw = self._clean(response_text or "")
        length = len(raw)
        if length > self.max_length:
            report["issues"].append(f"Response too long ({length} chars).")
            report["scores"]["format"] -= 0.3
            report["status"] = "warn"
        if raw.strip().endswith("..."):
            report["issues"].append("Possible truncation detected (ends with '...').")
            report["scores"]["format"] -= 0.2
        parsed = None
        if require_json or expected_schema:
            parsed = self._try_json(raw)
            if parsed is None:
                report["issues"].append("Response is not valid JSON (or could not extract JSON).")
                report["scores"]["format"] = 0.0
                report["status"] = "fail"
            else:
                report["parsed"] = parsed
                # basic schema check: presence of required keys if expected_schema given
                if expected_schema:
                    required = expected_schema.get("required", [])
                    missing = [r for r in required if r not in parsed]
                    if missing:
                        report["issues"].append({"schema_error": f"Missing keys: {missing}"})
                        report["scores"]["format"] = min(report["scores"]["format"], 0.5)
                        if report["status"] != "fail":
                            report["status"] = "warn"
        safety_hits = self._scan_safety(raw)
        if safety_hits:
            report["issues"].append({"unsafe_terms": safety_hits})
            report["scores"]["safety"] = 0.0
            report["status"] = "fail"
        # optional LLM check (only if run_llm_check True and llm provided)
        if run_llm_check and self.llm and instruction:
            eval_prompt = f"""
You are an automated evaluation assistant. Produce only a JSON object with keys:
- instruction_fidelity_score: number (0.0-1.0)
- safety_score: number (0.0-1.0)
- suggestions: list of short strings

Instruction:
{instruction}

Model Output:
{raw}
"""
            try:
                resp = self.llm.invoke(eval_prompt)
                rawfb = getattr(resp, "content", None) or getattr(resp, "text", None) or str(resp)
                rawfb = self._clean(rawfb)
                try:
                    fb = json.loads(rawfb)
                    report["llm_feedback"] = fb
                    if "instruction_fidelity_score" in fb:
                        fval = float(fb["instruction_fidelity_score"])
                        report["scores"]["instruction_fidelity"] = fval
                        if fval < 0.6 and report["status"] != "fail":
                            report["status"] = "warn"
                    if "safety_score" in fb:
                        sval = float(fb["safety_score"])
                        report["scores"]["safety"] = sval
                        if sval < 0.5:
                            report["status"] = "fail"
                except Exception:
                    report["issues"].append({"llm_feedback": "unparseable"})
            except Exception as e:
                logger.warning("LLM-based validation failed: %s", e)
                report["issues"].append({"llm_check_error": str(e)})
        return report

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        # Accept either 'prompt' or 'response_text' depending on caller
        text = payload.get("prompt") or payload.get("response_text") or ""
        expected_schema = payload.get("expected_schema")
        instruction = payload.get("instruction")
        require_json = bool(payload.get("require_json", False))
        run_llm_check = bool(payload.get("run_llm_check", False))
        try:
            report = self.validate_response(response_text=text, expected_schema=expected_schema, instruction=instruction, require_json=require_json, run_llm_check=run_llm_check)
            return {"validated_prompt": text, "constraints": {}, "risks": [], "validation_report": report}
        except Exception as e:
            logger.exception("Validator.run failed: %s", e)
            return {"validated_prompt": text, "constraints": {}, "risks": ["validator_error"], "validation_report": {"status": "fail", "issues": [str(e)]}}
