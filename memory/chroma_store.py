"""
ChromaDB Memory Store — Persistent vector memory for agents.
Stores task outputs, research findings, and decisions for retrieval.
"""
import os
import chromadb
from datetime import datetime


# Persistent storage path
_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "chromadb",
)


class MemoryStore:
    """ChromaDB-backed vector memory for the multi-agent system."""

    def __init__(self, db_path: str = None):
        self.db_path = db_path or _DB_PATH
        os.makedirs(self.db_path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.db_path)

    def get_collection(self, namespace: str = "general"):
        """Get or create a namespaced collection."""
        # ChromaDB collection names: alphanumeric + underscores
        safe_name = namespace.replace("/", "_").replace(" ", "_").lower()
        return self.client.get_or_create_collection(
            name=safe_name,
            metadata={"hnsw:space": "cosine"},
        )

    def store(
        self,
        content: str,
        namespace: str = "general",
        metadata: dict = None,
        doc_id: str = None,
    ):
        """Store a document in the vector memory."""
        collection = self.get_collection(namespace)
        doc_id = doc_id or f"doc_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

        meta = {
            "timestamp": datetime.now().isoformat(),
            "namespace": namespace,
        }
        if metadata:
            meta.update(metadata)

        collection.add(
            documents=[content],
            metadatas=[meta],
            ids=[doc_id],
        )
        return doc_id

    def search(
        self,
        query: str,
        namespace: str = "general",
        n_results: int = 5,
    ) -> list[dict]:
        """Search for similar documents in the vector memory."""
        collection = self.get_collection(namespace)

        if collection.count() == 0:
            return []

        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, collection.count()),
        )

        output = []
        for i in range(len(results["documents"][0])):
            output.append({
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if results.get("distances") else None,
                "id": results["ids"][0][i],
            })

        return output

    def store_task_output(
        self,
        task_description: str,
        output: str,
        agents_used: list[str],
        quality_score: int = 0,
    ):
        """Store a completed task output for future learning."""
        return self.store(
            content=f"TASK: {task_description}\n\nOUTPUT:\n{output}",
            namespace="task_outputs",
            metadata={
                "task": task_description[:200],
                "agents": ",".join(agents_used),
                "quality_score": quality_score,
                "type": "task_output",
            },
        )

    def store_research(
        self,
        topic: str,
        findings: str,
        sources: list[str] = None,
        confidence: str = "medium",
    ):
        """Store research findings with metadata."""
        return self.store(
            content=f"TOPIC: {topic}\n\nFINDINGS:\n{findings}",
            namespace="research",
            metadata={
                "topic": topic[:200],
                "sources": ",".join(sources or []),
                "confidence": confidence,
                "type": "research",
            },
        )

    def get_similar_tasks(self, task_description: str, n: int = 3) -> list[dict]:
        """Find similar past tasks for learning/reference."""
        return self.search(
            query=task_description,
            namespace="task_outputs",
            n_results=n,
        )

    def stats(self) -> dict:
        """Get memory statistics."""
        collections = self.client.list_collections()
        stats = {}
        for col in collections:
            stats[col.name] = col.count()
        return stats


# Module-level singleton
_store = None


def get_memory_store() -> MemoryStore:
    """Get the global memory store singleton."""
    global _store
    if _store is None:
        _store = MemoryStore()
    return _store
