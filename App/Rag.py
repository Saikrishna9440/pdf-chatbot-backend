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

        Args:
            qdrant_url (str): URL of the Qdrant instance.
            api_key (str, optional): API key for Qdrant cloud. Defaults to None.
            collection_name (str, optional): Collection name in Qdrant. Defaults to None.
            embedding_model (str): SentenceTransformer model to encode queries. Defaults to 'all-MiniLM-L6-v2'.
        """
        self.client = QdrantClient(url=qdrant_url, api_key=api_key)
        self.collection_name = collection_name
        self.embedding_model = SentenceTransformer(embedding_model)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
     
        # Encode query to vector
        query_vector = self.embedding_model.encode(query).tolist()

        # Search in Qdrant
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True
        )

        retrieved_chunks = []
        for res in results:
            payload = res.payload or {}
            chunk_data = {
                "text": payload.get("text", ""),
                "page": payload.get("page_number") or payload.get("page"),
                "source": payload.get("source", "unknown"),
                "score": float(res.score) if hasattr(res, "score") else None
            }

            # Add optional metadata if available
            optional_keys = [
                "scheme_name", "scheme_type", "eligibility", "benefits",
                "page_number", "description",
                "objective", "application_procedure", "regions_focus",
                "assistance_type", "application_link", "year"
            ]
            for key in optional_keys:
                if key in payload:
                    chunk_data[key] = payload[key]

            retrieved_chunks.append(chunk_data)

        return retrieved_chunks
