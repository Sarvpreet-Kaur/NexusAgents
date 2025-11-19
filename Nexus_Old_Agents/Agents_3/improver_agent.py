import uuid
import datetime
from typing import Dict, Any, Optional, List
from rag_manager import RAGManager


class ImproverNode:
    """
    ImproverNode
    -------------
    - Compares Reader plan vs Writer output (detect plan drift)
    - Collects Validator observations
    - Incorporates user feedback
    - Synthesizes corrective insights
    - Stores insights into RAG memory via RAGManager
    """

    def __init__(self, rag_manager: RAGManager):
        self.rag = rag_manager

    def _detect_plan_drift(self, plan: Dict[str, Any], writer_result: Dict[str, Any]) -> Dict[str, Any]:
        drift_report = {
            "missing_components": [],
            "extra_files": [],
            "alignment_score": 1.0,
            "observations": []
        }

        plan_components = set(plan.get("components", {}).keys()) if plan else set()
        writer_files = writer_result.get("files", []) if writer_result else []
        written_basenames = {f.rsplit(".", 1)[0].lower() for f in writer_files if isinstance(f, str)}

        missing = [c for c in plan_components if c.lower() not in written_basenames]
        if missing:
            drift_report["missing_components"] = missing
            drift_report["observations"].append(f"Missing code files for planned components: {', '.join(missing)}")

        plan_basenames = {c.lower() for c in plan_components}
        extra = [f for f in written_basenames if f not in plan_basenames]
        if extra:
            drift_report["extra_files"] = extra
            drift_report["observations"].append(f"Unexpected files generated: {', '.join(extra)}")

        total_expected = len(plan_components)
        matched = total_expected - len(missing)
        drift_report["alignment_score"] = round((matched / total_expected), 2) if total_expected > 0 else 1.0

        if drift_report["alignment_score"] < 1.0:
            drift_report["observations"].append(
                f"Plan-code alignment below 100% ({int(drift_report['alignment_score'] * 100)}%)."
            )
        else:
            drift_report["observations"].append("All planned components implemented correctly.")
        return drift_report

    def assimilate_and_store(
        self,
        reader_result: Dict[str, Any],
        writer_result: Dict[str, Any],
        validator_report: Optional[Dict[str, Any]],
        user_query: str,
        llm_used: str = "gpt-4o-mini",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        framework: Optional[str] = None,
        user_feedback: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Creates and stores an insight package in RAG with user feedback included.
        """

        session_id = f"S-{datetime.datetime.utcnow().strftime('%Y-%m-%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        plan = reader_result.get("plan") if reader_result else {}
        drift_report = self._detect_plan_drift(plan, writer_result or {})

        system_context = {
            "preferred_llm": llm_used,
            "preferred_embedding_model": embedding_model,
            "active_tools": ["reader", "writer", "validator", "improver"],
            "framework": framework or plan.get("framework", "Unknown")
        }

        behavioral_insights = {
            "user_style_preference": "structured and iterative",
            "code_framework_preference": system_context.get("framework"),
            "common_errors": [],
            "fix_patterns": []
        }

        if validator_report:
            issues = validator_report.get("issues")
            suggestions = validator_report.get("suggestions")
            if issues:
                behavioral_insights["common_errors"] = [str(i) for i in issues]
            if suggestions:
                behavioral_insights["fix_patterns"] = [str(s) for s in suggestions]

        recommendations = [
            "Ensure Reader-generated plan matches Writer output layout.",
            "Tighten validation to detect drift earlier."
        ]
        recommendations.extend(drift_report.get("observations", []))

        # Add user feedback
        if user_feedback:
            behavioral_insights["user_feedback"] = user_feedback
            recommendations.insert(0, f"User feedback: {user_feedback}")

        corrective_knowledge = {
            "insight_summary": (
                f"Execution for query: '{user_query}' | "
                f"Alignment score: {drift_report['alignment_score']*100:.0f}%."
            ),
            "recommendations": recommendations,
            "relevance_tags": [system_context["framework"], "plan-alignment", "feedback-loop"],
            "drift_report": drift_report,
            "writer_files": writer_result.get("files", []),
            "writer_output_dir": writer_result.get("output_dir")
        }

        insight_package = {
            "session_id": session_id,
            "created_at": datetime.datetime.utcnow().isoformat() + "Z",
            "user_query": user_query,
            "system_context": system_context,
            "behavioral_insights": behavioral_insights,
            "corrective_knowledge": corrective_knowledge,
            "validation_summary": validator_report or {}
        }

        try:
            rag_result = self.rag.add_corrective_insight(insight_package)
            return {
                "status": "ok" if rag_result.get("status") == "stored" else "failed",
                "rag_response": rag_result,
                "session_id": session_id
            }
        except Exception as e:
            return {"status": "error", "error": str(e), "session_id": session_id}

    def retrieve_relevant_insights(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        try:
            return self.rag.fetch_context(query, k=k)
        except Exception:
            return []
