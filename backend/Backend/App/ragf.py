# In App/Rag.py
from qdrant_client.http import models as qmodels

class RAGRetriever:
    def __init__(self, qdrant_url, api_key, collection_name, embedding_model="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        from qdrant_client import QdrantClient
        self.collection_name = collection_name
        self.client = QdrantClient(url=qdrant_url, api_key=api_key)
        self.model = SentenceTransformer(embedding_model)

    def retrieve(self, query, top_k=5, filters=None):
        query_embedding = self.model.encode(query).tolist()

        filter_obj = None
        if filters:
            must_conditions = []
            for key, value in filters.items():
                must_conditions.append(qmodels.FieldCondition(
                    key=key,
                    match=qmodels.MatchValue(value=value)
                ))
            filter_obj = qmodels.Filter(must=must_conditions)

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k,
            query_filter=filter_obj
        )

        return [r.payload for r in results]
