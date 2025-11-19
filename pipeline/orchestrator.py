# pipeline/orchestrator.py
import logging
from typing import Dict, Any
from dotenv import load_dotenv
load_dotenv() 

from common.rag_manager import RAGManager
from common.llm_client import LLMClient

from Agents.dynamic_prompt import DynamicPromptNode
from Agents.validator import LLMValidator
from Agents.reader import ReaderAgent
from Agents.debugger import DebuggerAgent
from Agents.writer import WriterAgent
from Agents.improver import ImproverAgent

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

class AgentOrchestrator:
    def __init__(self, rag: RAGManager = None, llm: LLMClient = None):
        self.rag = rag or RAGManager()
        self.llm = llm or LLMClient()
        self.dynamic = DynamicPromptNode(rag_manager=self.rag)
        self.validator = LLMValidator(llm_client=self.llm)
        self.debugger = DebuggerAgent()
        self.reader = ReaderAgent(llm_client=self.llm, validator=self.validator)
        self.writer = WriterAgent(llm_client=self.llm, validator=self.validator, debugger=self.debugger)
        self.improver = ImproverAgent(rag_manager=self.rag)

    def run(self, user_prompt: str, user_prefs: Dict[str, Any] = None) -> Dict[str, Any]:
        user_prefs = user_prefs or {}
        dynamic_out = self.dynamic.run({"user_query": user_prompt})
        logger.info("Dynamic prompt built.")
        validated = self.validator.run({"prompt": dynamic_out["prompt"], "require_json": False, "run_llm_check": True})
        logger.info("Validation completed.")
        if validated.get("validation_report", {}).get("status") == "fail" or "safety_failure" in validated.get("risks", []):
            logger.warning("Safety failure detected - aborting orchestration.")
            return {"status": "aborted", "reason": "safety_failure", "validation_report": validated.get("validation_report")}
        reader_res = self.reader.run({"validated_prompt": validated["validated_prompt"], "instruction": user_prefs.get("instruction")})
        if not reader_res.get("success"):
            return {"status": "failed", "phase": "reader", "error": reader_res.get("error"), "validation_report": reader_res.get("validation_report")}
        plan = reader_res["plan"]
        writer_res = self.writer.run({"plan": plan})
        improver_res = self.improver.run({
            "reader_result": reader_res,
            "writer_result": writer_res,
            "validator_report": validated.get("validation_report"),
            "user_query": user_prompt,
            "user_feedback": user_prefs.get("feedback"),
            "framework": plan.get("framework")
        })
        return {"status": "ok" if writer_res.get("status") == "success" else "partial", "plan": plan, "writer": writer_res, "improver": improver_res, "validation": validated}
