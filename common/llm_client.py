# common/llm_client.py
import os
import time
import logging
from typing import Any, Optional
from dotenv import load_dotenv
load_dotenv()

try:
    from groq import Groq
except Exception as e:
    raise ImportError("Install groq-python: pip install groq-python") from e

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

class LLMResponse:
    def __init__(self, content: str):
        self.content = content
        self.text = content

class LLMClient:
    def __init__(self,
                api_key: Optional[str] = None,
                model: str = "llama-3.3-70b-versatile",
                max_retries: int = 3,
                backoff_sec: float = 0.5,
                temperature: float = 0.0,
                max_tokens: int = 4096):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is required (env or api_key param).")
        self.client = Groq(api_key=self.api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.backoff_sec = backoff_sec

    def _extract_content(self, resp: Any) -> str:
        try:
            if hasattr(resp, "choices") and resp.choices:
                choice = resp.choices[0]
                if hasattr(choice, "message"):
                    msg = choice.message
                    if isinstance(msg, dict):
                        return msg.get("content") or msg.get("text") or ""
                    elif hasattr(msg, "content"):
                        return msg.content or ""
                if hasattr(choice, "text"):
                    return choice.text or ""
            if hasattr(resp, "content"):
                return resp.content
            return str(resp)
        except Exception:
            return str(resp)

    def invoke(self, prompt: str, timeout: int = 60) -> LLMResponse:
        attempts = 0
        last_err = None
        while attempts < self.max_retries:
            attempts += 1
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    timeout=timeout
                )
                content = self._extract_content(resp).strip()
                return LLMResponse(content)
            except Exception as e:
                last_err = e
                logger.warning("LLM invoke attempt %s failed: %s", attempts, e)
                time.sleep(self.backoff_sec * attempts)
        raise RuntimeError(f"LLM invoke failed after {attempts} attempts: {last_err}")
