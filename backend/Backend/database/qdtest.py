import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from Vector_store import QdrantManager

# Load environment variables
load_dotenv()
QDRANT_URL = os.getenv("qdrant_url")
QDRANT_API_KEY = os.getenv("qdrant_apikey")

def test_search():
    # Initialize Qdrant client and model
    qdrant = QdrantManager(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Ask user for query
    collection_name = "Govt_scheme"
    user_query = input("🔍 Enter your query: ").strip()

    # Encode query
    query_vector = model.encode([user_query])[0]

    # Search in Qdrant
    print("\n🔎 Searching in Qdrant...")
    results = qdrant.search(collection_name, query_vector, top_k=5)

    # Display results
    print(f"\n✅ Found {len(results)} results:\n")
    for i, res in enumerate(results, start=1):
        payload = res.payload
        print(f"Result {i}:")
        print(f"Score: {res.score:.4f}")
        print(f"Scheme Name: {payload.get('scheme_name', 'N/A')}")
        print(f"Description: {payload.get('description', 'N/A')[:200]}...")
        print(f"Eligibility: {payload.get('eligibility', 'N/A')[:200]}...")
        print("-" * 80)

if __name__ == "__main__":
    test_search()
