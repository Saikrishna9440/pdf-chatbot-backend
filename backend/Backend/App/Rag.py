from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from typing import List, Dict, Optional

class RAGRetriever:
    def __init__(
        self, 
        qdrant_url: str, 
        api_key: Optional[str] = None, 
        collection_name: Optional[str] = None, 
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the RAG retriever.
        """
        self.client = QdrantClient(url=qdrant_url, api_key=api_key)
        self.collection_name = collection_name

        # Load the embedding model once (fast inference)
        self.embedding_model = SentenceTransformer(embedding_model)

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.4) -> List[Dict]:
        """
        Retrieve the most relevant chunks from Qdrant above a score threshold.
        """
        # --- Encode query to vector ---
        query_vector = self.embedding_model.encode(query, normalize_embeddings=True).tolist()

        # --- Search in Qdrant with threshold filtering ---
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold  # 🔥 Filter directly in Qdrant
        )

        retrieved_chunks = []
        for res in results:
            payload = res.payload or {}
            chunk_data = {
                "text": payload.get("text", ""),
                "page": payload.get("page_number") or payload.get("page"),
                "source": payload.get("source", "Knowledge Base"),
                "score": float(res.score) if hasattr(res, "score") else None
            }

            # Include optional metadata
            for key in [
                "scheme_name", "scheme_type", "eligibility", "benefits",
                "page_number", "description", "objective",
                "application_procedure", "regions_focus",
                "assistance_type", "application_link", "year"
            ]:
                if key in payload:
                    chunk_data[key] = payload[key]

            retrieved_chunks.append(chunk_data)

        return retrieved_chunks
