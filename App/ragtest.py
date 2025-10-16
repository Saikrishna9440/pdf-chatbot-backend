# rag_test_cloud.py
from dotenv import load_dotenv
import os
from Rag import RAGRetriever
import json

def test_rag_retriever():
    load_dotenv()

    # Load Qdrant Cloud credentials
    qdrant_url = os.getenv("qdrant_url")  # e.g., https://<project-id>.qdrant.io
    qdrant_apikey = os.getenv("qdrant_apikey")
    collection_name = "msme_data"  # Ensure this matches your collection name

    # Initialize retriever
    retriever = RAGRetriever(
        qdrant_url=qdrant_url,
        api_key=qdrant_apikey,
        collection_name=collection_name
    )

    # Take query input from user
    query = input("Enter your query about Govt Schemes: ").strip()
    
    try:
        chunks = retriever.retrieve(query, top_k=5)

        if not chunks:
            print("No relevant results found in the knowledge base.")
            return

        print("\n🔎 Top results from Knowledge Base:\n")
        for i, chunk in enumerate(chunks, start=1):
            print(f"Result {i}:")
            print(chunk)
            
    except Exception as e:
        print("❌ Error while retrieving data:", e)

if __name__ == "__main__":
    test_rag_retriever()
