import os
import uuid
import json
from typing import List, Dict
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class RAGManager:
    """Handles storing and retrieving corrective and validation data for the system."""

    def __init__(self, persist_dir: str = "./rag_memory"):
        # Directory where the Chroma database will be stored
        self.persist_dir = persist_dir
        self.embeddings = embedding_model

        # Initialize the Chroma vector database
        self.db = Chroma(
            collection_name="corrective_memory",
            embedding_function=self.embeddings,
            persist_directory=persist_dir
        )

    def add_corrective_insight(self, insight_package: Dict):
        """
        Saves a structured insight into the vector database.
        The stored data includes system context, behavioral patterns,
        corrective knowledge, and optional validation results.
        """
        try:
            # Ensure all required sections exist in the stored data
            structured_data = {
                "session_id": insight_package.get("session_id"),
                "system_context": insight_package.get("system_context", {}),
                "behavioral_insights": insight_package.get("behavioral_insights", {}),
                "corrective_knowledge": insight_package.get("corrective_knowledge", {}),
                "validation_summary": insight_package.get("validation_summary", {})
            }

            # Convert the dictionary to a JSON-formatted string for storage
            paragraph = json.dumps(structured_data, indent=2)

            # Store the text along with metadata and a unique identifier
            self.db.add_texts(
                texts=[paragraph],
                metadatas=[{"session_id": structured_data["session_id"]}],
                ids=[str(uuid.uuid4())]
            )
            self.db.persist()

            print(f"Insight stored for session: {structured_data['session_id']}")
            return {"status": "stored", "session_id": structured_data["session_id"]}
        except Exception as e:
            print(f"Error storing insight: {e}")
            return {"status": "failed", "error": str(e)}

    def fetch_context(self, query: str, k: int = 3) -> List[Dict]:
        """
        Searches the memory for insights that are most relevant to the given query.
        Returns a list of the top 'k' similar entries.
        """
        try:
            results = self.db.similarity_search_with_score(query, k=k)
            contexts = [{"text": doc.page_content, "similarity": score} for doc, score in results]
            return contexts
        except Exception as e:
            print(f"Error fetching context: {e}")
            return []

    def clear_memory(self, confirm=False):
        """
        Deletes the entire stored memory if confirmation is provided.
        Useful for resetting the database during testing or re-initialization.
        """
        if confirm:
            self.db.delete_collection()
            print("Memory cleared.")
        else:
            print("Pass confirm=True to clear memory.")
