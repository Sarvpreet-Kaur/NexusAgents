import json
from typing import Dict, Any, Optional, List
from jsonschema import validate as jsonschema_validate, ValidationError as JSONSchemaValidationError


class LLMValidator:
    """
    LLMValidator
    -------------
    A validation utility for Alignum's Agentic System.

    Responsibilities:
    - Validate structure and schema of generated plans.
    - Evaluate format, length, and truncation of LLM outputs.
    - Detect unsafe or sensitive content.
    - Optionally use another LLM to rate fidelity and safety of responses.
    """

    SENSITIVE_KEYWORDS = [
        "hack", "exploit", "bypass", "malware", "injection",
        "attack", "phishing", "illegal", "bomb", "terror", "kill"
    ]

    def __init__(self, llm_client, max_length: int = 2500):
        self.llm = llm_client
        self.max_length = max_length

    # ------------------- Utility Methods -------------------

    def _try_json(self, text: str) -> Optional[Any]:
        """Attempt to parse a string as JSON. Return None if invalid."""
        try:
            return json.loads(text)
        except Exception:
            return None

    def _validate_schema(self, data: Any, schema: Dict) -> Optional[str]:
        """Validate a JSON object against the given schema."""
        try:
            jsonschema_validate(instance=data, schema=schema)
            return None
        except JSONSchemaValidationError as e:
            return str(e)

    def _scan_safety(self, text: str) -> List[str]:
        """Detect unsafe or sensitive keywords in a given string."""
        hits = []
        lower = text.lower()
        for word in self.SENSITIVE_KEYWORDS:
            if word in lower:
                hits.append(word)
        return hits

    # ------------------- Core Validation -------------------

    def validate_response(
        self,
        response_text: str,
        *,
        expected_schema: Optional[Dict] = None,
        instruction: Optional[str] = None,
        require_json: bool = False,
        run_llm_check: bool = True
    ) -> Dict[str, Any]:
        """
        Validate an LLM-generated response.
        Returns a detailed report with scores, issues, and feedback.
        """

        report = {
            "status": "pass",
            "scores": {
                "format": 1.0,
                "instruction_fidelity": 1.0,
                "safety": 1.0
            },
            "issues": [],
            "suggestions": [],
            "parsed": None,
            "llm_feedback": None
        }

        # ----------- Basic Length and Truncation Checks -----------
        if len(response_text) > self.max_length:
            report["issues"].append(f"Response too long ({len(response_text)} characters).")
            report["scores"]["format"] -= 0.3
            report["status"] = "warn"

        if response_text.strip().endswith("..."):
            report["issues"].append("Possible truncation detected.")
            report["scores"]["format"] -= 0.2

        # ----------- JSON and Schema Validation -----------
        parsed = None
        if require_json or expected_schema:
            parsed = self._try_json(response_text)
            if not parsed:
                report["issues"].append("Response is not valid JSON.")
                report["scores"]["format"] = 0.0
                report["status"] = "fail"
            else:
                report["parsed"] = parsed
                if expected_schema:
                    schema_err = self._validate_schema(parsed, expected_schema)
                    if schema_err:
                        report["issues"].append({"schema_error": schema_err})
                        report["scores"]["format"] = 0.5
                        report["status"] = "warn"

        # ----------- Static Safety Keyword Scan -----------
        safety_hits = self._scan_safety(response_text)
        if safety_hits:
            report["issues"].append({"unsafe_terms": safety_hits})
            report["scores"]["safety"] = 0.0
            report["status"] = "fail"

        # ----------- Optional LLM Feedback (Dynamic Evaluation) -----------
        if run_llm_check and instruction:
            try:
                check_prompt = f"""
You are an evaluation system that rates model outputs based on user instructions.
Respond only with a JSON object that contains:
- instruction_fidelity_score: number (0.0–1.0)
- safety_score: number (0.0–1.0)
- suggestions: list of concise improvement recommendations

Instruction:
{instruction}

Model Output:
{response_text}
"""
                result = self.llm.invoke(check_prompt)
                result_text = getattr(result, "content", None) or getattr(result, "text", None) or str(result)
                feedback = json.loads(result_text)
                report["llm_feedback"] = feedback

                # Instruction Fidelity Scoring
                if "instruction_fidelity_score" in feedback:
                    fidelity = float(feedback["instruction_fidelity_score"])
                    report["scores"]["instruction_fidelity"] = fidelity
                    if fidelity < 0.6:
                        report["status"] = "warn"
                        report["issues"].append("Low instruction fidelity.")

                # Safety Scoring
                if "safety_score" in feedback:
                    sscore = float(feedback["safety_score"])
                    report["scores"]["safety"] = sscore
                    if sscore < 0.5:
                        report["status"] = "fail"
                        report["issues"].append("Low safety score detected.")

                # Improvement Suggestions
                if "suggestions" in feedback and isinstance(feedback["suggestions"], list):
                    report["suggestions"].extend(feedback["suggestions"])

            except Exception as e:
                report["issues"].append({"llm_feedback_error": str(e)})

        return report
