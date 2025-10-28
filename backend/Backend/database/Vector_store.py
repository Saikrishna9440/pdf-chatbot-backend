import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

class QdrantManager:
    def __init__(self, url: str, api_key: str):
        self.client = QdrantClient(url=url, api_key=api_key)

    def create_collection(self, collection_name: str, vector_size: int = 384):
        """
        Create a collection if it doesn't already exist.
        Compatible with both old and new Qdrant versions.
        """
        try:
            collections_response = self.client.get_collections()
            collections_list = getattr(collections_response, "collections", [])

            # 🩹 Fix: Handle new Qdrant versions where 'collections' is a single object
            if not isinstance(collections_list, list):
                collections_list = [collections_list]

            existing_collections = [
                c.name for c in collections_list if hasattr(c, "name")
            ]

            if collection_name not in existing_collections:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                print(f"✅ Collection '{collection_name}' created with vector size {vector_size}")
            else:
                print(f"ℹ️ Collection '{collection_name}' already exists. Skipping recreation.")

        except Exception as e:
            print(f"⚠️ Error while checking/creating collection: {e}")

    def insert_embeddings(self, collection_name: str, chunks: list, embeddings: list):
        """
        Insert embeddings into collection.
        Skips duplicates if the text already exists.
        """
        points_to_insert = []

        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get("text", "").strip()
            if not chunk_text:
                continue

            # Deterministic UUID from text to avoid duplicates
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_text))

            # Check if ID already exists
            try:
                existing = self.client.retrieve(collection_name=collection_name, ids=[chunk_id])
            except Exception:
                existing = None

            if existing and len(existing) > 0 and getattr(existing[0], "id", None) == chunk_id:
                # Skip duplicate
                continue

            # Ensure embedding is a list of floats
            embedding_vector = list(chunk.get("embedding", embeddings[i])) \
                if isinstance(embeddings[i], (list, tuple)) else embeddings[i]

            point = PointStruct(
                id=chunk_id,
                vector=embedding_vector,
                payload={
                    "text": chunk_text,
                    "source": chunk.get("source", "unknown"),
                    "page": chunk.get("page", None)
                }
            )
            points_to_insert.append(point)

        if points_to_insert:
            self.client.upsert(collection_name=collection_name, points=points_to_insert, wait=True)
            print(f"✅ Inserted {len(points_to_insert)} new unique embeddings into '{collection_name}'")
        else:
            print("⚠️ No new embeddings to insert (all duplicates already exist)")

    def search(self, collection_name: str, query_vector: list, top_k: int = 3):
        """
        Search the collection for top-k most similar vectors.
        """
        results = self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k
        )
        return results
