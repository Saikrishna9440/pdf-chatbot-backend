import uuid
import os
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType
)


class QdrantManager:
    def __init__(self, url: str, api_key: str):
        self.client = QdrantClient(url=url, api_key=api_key)

    def create_collection(self, collection_name: str, vector_size: int = 384):
        """Create collection if not exists (compatible with new Qdrant versions)."""
        try:
            collections_response = self.client.get_collections()
            collections_list = getattr(collections_response, "collections", [])
            if not isinstance(collections_list, list):
                collections_list = [collections_list]

            existing_collections = [c.name for c in collections_list if hasattr(c, "name")]

            if collection_name not in existing_collections:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                print(f"✅ Collection '{collection_name}' created.")
            else:
                print(f"ℹ️ Collection '{collection_name}' already exists.")

            # ✅ Ensure index exists for 'source' payload
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name="source",
                    field_schema=PayloadSchemaType.KEYWORD
                )
                print("✅ Created keyword index for 'source' field.")
            except Exception as e:
                if "already exists" in str(e).lower():
                    print("ℹ️ 'source' index already exists.")
                else:
                    print(f"⚠️ Error creating 'source' index: {e}")

        except Exception as e:
            print(f"⚠️ Error creating collection: {e}")

    def insert_embeddings(self, collection_name: str, chunks: list, embeddings: list):
        """Insert embeddings into collection (extract PDF file name automatically)."""
        points_to_insert = []

        for i, chunk in enumerate(chunks):
            chunk_text = chunk.get("text", "").strip()
            if not chunk_text:
                continue

            # ✅ Extract just the PDF filename
            source_path = str(chunk.get("source", "")).strip()
            if source_path and source_path.lower().endswith(".pdf"):
                source_name = os.path.basename(source_path)
            else:
                source_name = "unknown.pdf"

            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_text))

            # Skip if already exists
            try:
                existing = self.client.retrieve(collection_name=collection_name, ids=[chunk_id])
            except Exception:
                existing = None

            if existing and len(existing) > 0 and getattr(existing[0], "id", None) == chunk_id:
                continue

            # Ensure embedding is a list
            embedding_vector = (
                embeddings[i] if isinstance(embeddings[i], list) else list(embeddings[i])
            )

            points_to_insert.append(
                PointStruct(
                    id=chunk_id,
                    vector=embedding_vector,
                    payload={
                        "text": chunk_text,
                        "source": source_name,
                        "page": chunk.get("page", None)
                    }
                )
            )

        if points_to_insert:
            self.client.upsert(collection_name=collection_name, points=points_to_insert, wait=True)
            print(f"✅ Inserted {len(points_to_insert)} new embeddings into '{collection_name}'.")
        else:
            print("⚠️ No new embeddings to insert (all duplicates already exist).")

    def search(self, collection_name: str, query_vector: list, top_k: int = 3, filters: dict = None):
        """Search Qdrant with optional filters (e.g., {"source": "temp_central.pdf"})."""
        query_filter = None

        # ✅ Apply filters only if provided
        if filters:
            try:
                # Ensure 'source' index exists before filtering
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name="source",
                    field_schema=PayloadSchemaType.KEYWORD
                )
            except Exception as e:
                if "already exists" not in str(e).lower():
                    print(f"⚠️ Warning: Couldn't ensure index for filter field - {e}")

            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            query_filter = Filter(must=conditions)

        # ✅ Perform search
        results = self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            query_filter=query_filter,
            limit=top_k
        )

        return results
