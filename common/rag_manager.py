# common/rag_manager.py
from typing import List, Dict, Any

class RAGManager:
    """
    Minimal RAG manager stub. Replace with real vector DB integration.
    Stores simple in-memory list of documents (for tests and dev).
    """
    def __init__(self):
        self._store = []

    def fetch_context(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        # naive: return most recent k items
        return list(reversed(self._store))[:k]

    def add_corrective_insight(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        self._store.append(doc)
        return {"status": "stored", "id": f"mem-{len(self._store)}"}
