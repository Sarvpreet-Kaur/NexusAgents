# agents/dynamic_prompt.py
import html
import json
import logging
import re
import textwrap
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Sequence
from dotenv import load_dotenv
load_dotenv()

from common.base import BaseAgent

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

_PII_PATTERNS = [
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"\b(?:\+?\d{1,3}[\s\-\(\)]*)?(?:\d{3}[\s\-\)]*\d{3}[\s\-\)]*\d{4})\b"),
]

DEFAULT_MAX_CHARS = 1800
DEFAULT_MAX_BULLETS = 8
DEFAULT_SNIPPET_CHARS = 400
DEFAULT_K = 3

@dataclass
class PromptResult:
    prompt: str
    used_contexts: List[Dict[str, Any]]
    merged_context: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class DynamicPromptNode(BaseAgent):
    def __init__(self, rag_manager, max_chars: int = DEFAULT_MAX_CHARS, max_bullets: int = DEFAULT_MAX_BULLETS):
        self.rag = rag_manager
        self.max_chars = max_chars
        self.max_bullets = max_bullets

    def _redact_pii(self, text: str, mask: str = "[REDACTED]") -> str:
        if not isinstance(text, str):
            return text
        s = text
        for pat in _PII_PATTERNS:
            s = pat.sub(mask, s)
        return s

    def _safe_json_load(self, text: str) -> Optional[Dict[str, Any]]:
        if not isinstance(text, str):
            return None
        s = html.unescape(text).strip()
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            start = s.find("{")
            end = s.rfind("}")
            if 0 <= start < end:
                try:
                    parsed = json.loads(s[start:end+1])
                    if isinstance(parsed, dict):
                        return parsed
                except Exception:
                    return None
        return None

    def _normalize_and_sort(self, contexts: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen = set()
        unique = []
        for ctx in contexts:
            if not isinstance(ctx, dict):
                ctx = {"text": str(ctx)}
            txt = (ctx.get("text") or "").strip()
            ctx_id = ctx.get("id") or None
            fingerprint = (ctx_id or txt[:200]).strip()
            if not fingerprint or fingerprint in seen:
                continue
            seen.add(fingerprint)
            unique.append(ctx)

        def score_fn(c):
            return float(c.get("similarity") or c.get("score") or 0.0)

        try:
            unique.sort(key=score_fn, reverse=True)
        except Exception:
            pass
        return unique

    def _format_memory_block(self, raw_ctx: Dict[str, Any], index: int) -> str:
        raw_text = (raw_ctx.get("text") or "").strip()
        parsed = self._safe_json_load(raw_text)
        if parsed:
            sys = parsed.get("system_context") or {}
            corr = parsed.get("corrective_knowledge") or {}
            val = parsed.get("validation_summary") or {}
            preferred_framework = sys.get("framework") or sys.get("preferred_framework") or "N/A"
            preferred_language = sys.get("preferred_language") or sys.get("preferred_language") or "N/A"
            insight = corr.get("insight_summary") or corr.get("recommendations") or "N/A"
            recurrent_issues = val.get("recurrent_issues") or "N/A"
            block = textwrap.dedent(f"""
            [Memory Block {index}]
            id: {raw_ctx.get('id', 'unknown')}
            source: {raw_ctx.get('source', 'unknown')}
            Preferred Framework: {preferred_framework}
            Preferred Language: {preferred_language}
            Insight Summary: {insight}
            Common Validation Issues: {recurrent_issues}
            """).strip()
            return self._redact_pii(block)
        snippet = raw_text.replace("\n", " ").strip()
        if len(snippet) > DEFAULT_SNIPPET_CHARS:
            snippet = snippet[:DEFAULT_SNIPPET_CHARS].rstrip() + " ...[truncated]"
        return self._redact_pii(f"[Unparsed Memory Block {index}] {snippet}")

    def _merge_contexts(self, contexts: List[Dict[str, Any]], budget: Optional[int] = None) -> str:
        budget = budget or self.max_chars
        blocks = []
        for i, ctx in enumerate(contexts, start=1):
            blocks.append(self._format_memory_block(ctx, i))
        merged = "\n\n".join(blocks)
        if len(merged) <= budget:
            return merged
        truncated = []
        remaining = budget
        for b in blocks:
            b_len = len(b) + 2
            if b_len <= remaining:
                truncated.append(b)
                remaining -= b_len
            else:
                words = b.split()
                out = []
                cur = 0
                for w in words:
                    if cur + len(w) + 1 > remaining:
                        break
                    out.append(w)
                    cur += len(w) + 1
                if out:
                    truncated.append(" ".join(out).rstrip() + " ...[truncated]")
                break
        return "\n\n".join(truncated)

    def _summarize_memory_bullets(self, contexts: List[Dict[str, Any]]) -> str:
        bullets = []
        for ctx in contexts:
            parsed = self._safe_json_load(ctx.get("text", "") or "")
            if not parsed:
                raw = (ctx.get("text") or "").strip()
                if raw:
                    first_line = raw.splitlines()[0][:120].strip()
                    bullets.append(first_line)
                continue
            corr = parsed.get("corrective_knowledge") or {}
            sys = parsed.get("system_context") or {}
            val = parsed.get("validation_summary") or {}
            if corr.get("insight_summary"):
                bullets.append(str(corr.get("insight_summary")))
            if isinstance(corr.get("recommendations"), list):
                for r in corr.get("recommendations", []):
                    bullets.append(f"Recommendation: {r}")
            if sys.get("framework"):
                bullets.append(f"Preferred framework: {sys.get('framework')}")
            if sys.get("preferred_language"):
                bullets.append(f"Preferred language: {sys.get('preferred_language')}")
            if val.get("recurrent_issues"):
                bullets.append(f"Validation issues: {val.get('recurrent_issues')}")
            if len(bullets) >= self.max_bullets:
                break
        if not bullets:
            return "No useful past insights found."
        joined = "\n".join(f"- {b}" for b in bullets[: self.max_bullets])
        if len(joined) > self.max_chars:
            return textwrap.shorten(joined, width=self.max_chars, placeholder=" ...")
        return joined

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_query = payload.get("user_query", "")
        k = int(payload.get("k", DEFAULT_K))
        if not isinstance(user_query, str) or not user_query.strip():
            raise ValueError("user_query must be a non-empty string")
        try:
            raw_contexts = self.rag.fetch_context(user_query, k=k) or []
        except Exception as e:
            logger.exception("RAG fetch failed: %s", e)
            raw_contexts = []
        contexts = self._normalize_and_sort(raw_contexts)[:k]
        if not contexts:
            prompt = textwrap.dedent(f"""
            [No Prior Memory Found]
            Proceed with default reasoning.

            [User Objective]
            {user_query}

            [Instruction]
            You are the Reader Agent, the autonomous planner.
            Design a complete multi-agent architecture that the WriterAgent can implement.

            Requirements:
            1. Choose framework: LangGraph, CrewAI, or AutoGen.
            2. Choose language: Python or JavaScript.
            3. Output strictly valid JSON following this schema:

            {{
                "framework": "string",
                "language": "string",
                "llm": "string",
                "embedding_model": "string",
                "components": "object or array",
                "termination_policy": "object",
                "files": "array or null"
            }}

            4. Each component must include: name, description, inputs, outputs, dependencies.
            5. Return ONLY the JSON object. No markdown or commentary.
            """.strip())
            return PromptResult(prompt=prompt, used_contexts=[], merged_context="").to_dict()
        merged_context = self._merge_contexts(contexts, budget=self.max_chars)
        bullets = self._summarize_memory_bullets(contexts)
        advisory_header = textwrap.dedent(f"""
        [Learned Insights — Advisory]
        {bullets}

        NOTE: These insights are advisory only. Follow user's explicit objective if there's conflict.
        """).strip()
        prompt = textwrap.dedent(f"""
        {advisory_header}

        [Dynamic Context — Provenance included where available]
        {merged_context}

        [User Objective]
        {user_query}

        [Instruction]
        You are the Reader Agent (planner). Using advisory insights above if useful, design an agent-based system
        architecture the WriterAgent can implement. Output strictly valid JSON matching the schema below
        and include component-level inputs, outputs, and dependencies. Provide provenance via 'source' or 'id'
        fields where applicable.

        JSON Schema:
        {{
            "framework": "string",
            "language": "string",
            "llm": "string",
            "embedding_model": "string",
            "components": "object or array",
            "termination_policy": "object",
            "files": "array or null"
        }}

        Return ONLY the JSON object. No extra commentary.
        """.strip())
        return PromptResult(prompt=prompt, used_contexts=contexts, merged_context=merged_context).to_dict()
