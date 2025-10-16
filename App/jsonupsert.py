# upload_to_qdrant.py
import json
import os
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

# ---------------- Environment ----------------
load_dotenv()
QDRANT_URL = os.getenv("qdrant_url")
QDRANT_API_KEY = os.getenv("qdrant_apikey")

# ---------------- Constants ----------------
COLLECTION_NAME = "msme_data"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------- Initialize Clients ----------------
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
model = SentenceTransformer(EMBED_MODEL)

# ---------------- Functions ----------------
def create_collection():
    """Create Qdrant collection if it does not exist."""
    try:
        qdrant.get_collection(COLLECTION_NAME)
        print(f"✅ Collection '{COLLECTION_NAME}' already exists.")
    except Exception:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=model.get_sentence_embedding_dimension(),
                distance=models.Distance.COSINE,
            ),
        )
        print(f"✅ Collection '{COLLECTION_NAME}' created successfully.")


def load_json_data(file_path: str):
    """Load JSON data from file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ JSON file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("❌ JSON file must contain a list of schemes.")
    
    print(f"📦 Loaded {len(data)} records from {file_path}")
    return data


def upsert_to_qdrant(data_list):
    """Generate embeddings and upsert points to Qdrant."""
    points = []
    for scheme in data_list:
        if "full_text_for_embedding" not in scheme:
            print(f"⚠️ Skipping {scheme.get('scheme_name', 'Unknown')} — no text for embedding.")
            continue

        embedding = model.encode(scheme["full_text_for_embedding"]).tolist()

        # Add full_text_for_embedding into payload as 'text'
        payload = {k: v for k, v in scheme.items() if k != "full_text_for_embedding"}
        payload["text"] = scheme["full_text_for_embedding"]

        points.append(
            models.PointStruct(
                id=scheme["id"],
                vector=embedding,
                payload=payload
            )
        )

    if points:
        qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"✅ Successfully upserted {len(points)} records into '{COLLECTION_NAME}'.")
    else:
        print("⚠️ No valid data to upload.")



# ---------------- Main ----------------
if __name__ == "__main__":
    json_file_path = input("Enter path to your MSME JSON file: ").strip()
    create_collection()
    data = load_json_data(json_file_path)
    upsert_to_qdrant(data)
