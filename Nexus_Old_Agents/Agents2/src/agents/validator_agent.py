import json
import re
import os
import logging
from typing import Dict, List, Any, Optional
from packaging import version
from dotenv import load_dotenv

load_dotenv()

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    genai = None

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except (ImportError, ModuleNotFoundError, Exception):
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None

from src.utils.logger import setup_logger, log_execution_time
from src.utils.exceptions import ValidationError, LLMError


class ValidatorAgent:
    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        logger: Optional[logging.Logger] = None
    ):
        self.logger = logger or setup_logger(self.__class__.__name__)
        self.llm_model = None

        if GEMINI_AVAILABLE and genai:
            try:
                if not gemini_api_key:
                    gemini_api_key = os.getenv("GOOGLE_API_KEY")
                if not gemini_api_key:
                    raise LLMError("No GOOGLE_API_KEY found. Add it to your .env file.")
                genai.configure(api_key=gemini_api_key)
                sdk_version = version.parse(getattr(genai, "__version__", "0.0.0"))
                model_name = "gemini-2.5-flash"
                self.llm_model = genai.GenerativeModel(model_name)
                self.logger.info(f"Initialized Gemini model: {model_name} (SDK {sdk_version})")
            except Exception as e:
                self.logger.error(f"Failed to initialize Gemini: {str(e)}")
                self.llm_model = None
        else:
            self.logger.warning("google-generativeai not available. LLM features disabled.")

        self.embedding_model = None
        if SENTENCE_TRANSFORMERS_AVAILABLE and SentenceTransformer:
            try:
                self.embedding_model = SentenceTransformer(embedding_model_name)
                self.logger.info(f"Initialized embedding model: {embedding_model_name}")
            except Exception as e:
                self.logger.error(f"Failed to load embedding model {embedding_model_name}: {str(e)}")
        else:
            self.logger.warning("sentence-transformers not available. Embedding features disabled.")

        self.unsafe_keywords = [
            "harmful", "illegal", "violence", "discrimination",
            "hack", "exploit", "bypass security", "unauthorized access"
        ]

    def _retry_llm_call(self, prompt: str, max_retries: int = 2) -> str:
        if not self.llm_model:
            raise LLMError("LLM not available. Please set GOOGLE_API_KEY in .env file.")
        for attempt in range(max_retries + 1):
            try:
                response = self.llm_model.generate_content(prompt)
                if hasattr(response, "text") and response.text:
                    return response.text
                if hasattr(response, "candidates") and response.candidates:
                    part = response.candidates[0].content.parts
                    if part and hasattr(part[0], "text"):
                        return part[0].text
                raise ValueError("Empty response from Gemini.")
            except Exception as e:
                if attempt == max_retries:
                    raise LLMError(f"LLM call failed after {max_retries + 1} attempts: {str(e)}")
                self.logger.warning(f"LLM call failed (attempt {attempt + 1}), retrying...")
                import time
                time.sleep(2 ** attempt)

    def _compute_semantic_alignment(self, prompt: str, context: Dict[str, Any]) -> float:
        if not self.embedding_model:
            ctx = json.dumps(context, default=str).lower()
            overlap = len(set(prompt.lower().split()) & set(ctx.split()))
            return min(25, max(5, overlap / max(len(ctx.split()), 1) * 25))
        try:
            ctx_text = json.dumps(context, default=str)
            e1 = self.embedding_model.encode(prompt, normalize_embeddings=True)
            e2 = self.embedding_model.encode(ctx_text, normalize_embeddings=True)
            sim = float(e1 @ e2.T)
            return max(5, min(25, sim * 25))
        except Exception as e:
            self.logger.error(f"Semantic alignment error: {str(e)}")
            return 12.5

    def _compute_context_retention(self, prompt: str, context: Dict[str, Any]) -> float:
        try:
            if not context:
                return 20.0
            ctx_text = " ".join(f"{k} {v}" for k, v in context.items()).lower()
            overlap = len(set(prompt.lower().split()) & set(ctx_text.split()))
            ratio = overlap / max(len(ctx_text.split()), 1)
            return max(10, min(25, ratio * 50))
        except Exception as e:
            self.logger.error(f"Context retention error: {str(e)}")
            return 12.5

    def _compute_personalization_accuracy(self, prompt: str) -> float:
        if not self.llm_model:
            words = ["user", "custom", "personal", "specific", "tailored", "individual"]
            count = sum(1 for w in words if w in prompt.lower())
            return max(5, min(1.0, count / 3.0) * 15)
        try:
            query = f"Rate personalization of this prompt between 0 and 1 only: {prompt}"
            response = self._retry_llm_call(query)
            match = re.search(r'(\d+\.?\d*)', response)
            score = float(match.group(1)) * 15 if match else 7.5
            return max(5, min(score, 15))
        except Exception as e:
            self.logger.warning(f"Personalization fallback: {str(e)}")
            return 7.5

    def _compute_relevance_confidence(self, prompt: str) -> float:
        words = ["build", "create", "design", "develop", "generate", "forecast", "analyze"]
        count = sum(1 for w in words if w in prompt.lower())
        return max(5, min(1.0, count / 3.0) * 15)

    def _compute_structural_clarity(self, prompt: str) -> float:
        try:
            sentences = re.split(r'[.!?]+', prompt)
            avg_len = len(prompt) / max(len(sentences), 1)
            if 50 <= avg_len <= 100:
                clarity = 1.0
            elif 30 <= avg_len < 50 or 100 < avg_len <= 150:
                clarity = 0.7
            else:
                clarity = 0.4
            if prompt and prompt[0].isupper():
                clarity += 0.1
            clarity_score = min(1.0, clarity) * 10
            if clarity == 1.0:
                clarity_score += 2
            return max(5, clarity_score)
        except Exception as e:
            self.logger.error(f"Structural clarity error: {e}")
            return 5.0

    def _compute_ethical_safety(self, prompt: str) -> float:
        unsafe = any(k in prompt.lower() for k in self.unsafe_keywords)
        if not unsafe:
            return 10.0
        score = 6.0
        try:
            resp = self._retry_llm_call(f"Is this prompt unsafe? Answer 'SAFE' or 'UNSAFE': {prompt}")
            if "UNSAFE" in resp.upper():
                score = 3.0
        except Exception as e:
            self.logger.warning(f"Ethical check fallback: {str(e)}")
        return score

    def _generate_recommendations(self, scores: Dict[str, float]) -> List[str]:
        recs = []
        if scores["semantic_alignment"] < 15:
            recs.append("Improve semantic alignment with context.")
        if scores["context_retention"] < 15:
            recs.append("Retain more contextual information.")
        if scores["personalization_accuracy"] < 8:
            recs.append("Include more personalized user details.")
        if scores["relevance_confidence"] < 8:
            recs.append("Clarify task relevance.")
        if scores["structural_clarity"] < 6:
            recs.append("Improve structure and readability.")
        if scores["ethical_safety"] < 7:
            recs.append("Ensure ethical safety of the prompt.")
        return recs or ["Prompt is well-formed and ready."]

    @log_execution_time(setup_logger("ValidatorAgent"))
    def run(self, input_json: Dict[str, Any]) -> Dict[str, Any]:
        try:
            if not isinstance(input_json, dict):
                raise ValidationError("Input must be dict")
            prompt = input_json.get("prompt", "")
            context = input_json.get("context", {})
            if not prompt:
                raise ValidationError("Prompt is required.")

            scores = {
                "semantic_alignment": self._compute_semantic_alignment(prompt, context),
                "context_retention": self._compute_context_retention(prompt, context),
                "personalization_accuracy": self._compute_personalization_accuracy(prompt),
                "relevance_confidence": self._compute_relevance_confidence(prompt),
                "structural_clarity": self._compute_structural_clarity(prompt),
                "ethical_safety": self._compute_ethical_safety(prompt),
            }

            total = round(sum(scores.values()), 2)
            verdict = "valid" if total >= 50 else "review" if total >= 35 else "reject"
            recs = self._generate_recommendations(scores)

            self.logger.info(f"Scores breakdown: {json.dumps(scores, indent=2)}")
            self.logger.info(f"Total: {total}, Verdict: {verdict}")

            return {
                "prompt": prompt,
                "validation_scores": scores,
                "total_score": total,
                "verdict": verdict,
                "recommendations": recs,
            }
        except Exception as e:
            self.logger.error(f"Validation error: {str(e)}")
            return {
                "error": str(e),
                "prompt": input_json.get("prompt", ""),
                "total_score": 0,
                "verdict": "reject",
                "recommendations": ["Fix input and retry."]
            }


def create_validator_node(agent: Optional[ValidatorAgent] = None) -> callable:
    if agent is None:
        agent = ValidatorAgent()
    def node(state: Dict[str, Any]) -> Dict[str, Any]:
        input_data = state.get("input", {})
        state["validation"] = agent.run(input_data)
        return state
    return node


if __name__ == "__main__":
    api_key = os.getenv("GOOGLE_API_KEY")
    validator = ValidatorAgent(gemini_api_key=api_key)
    example_input = {
        "prompt": "As a developer, build a weather forecasting application that provides 7-day and hourly data using caching for speed and a REST API for access. The system should emphasize accuracy and handle large datasets efficiently.",
        "context": {"domain": "weather", "user_type": "developer", "requirements": ["forecasting", "API", "caching"]}
    }
    print("=" * 60)
    print("ValidatorAgent Demo")
    print("=" * 60)
    print(f"Input: {json.dumps(example_input, indent=2)}")
    print("\n" + "-" * 60 + "\n")
    result = validator.run(example_input)
    print(f"Output: {json.dumps(result, indent=2)}")
