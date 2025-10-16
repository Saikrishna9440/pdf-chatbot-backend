from pymongo import MongoClient
from datetime import datetime
import os
from dotenv import load_dotenv
from bson import ObjectId

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
chat_collection = db[COLLECTION_NAME]

# ✅ Save chat
def save_chat(chat_id, user_query, bot_response):
    chat_data = {
        "chat_id": chat_id,
        "query": user_query,
        "response": bot_response,
        "timestamp": datetime.utcnow()
    }
    chat_collection.insert_one(chat_data)
    return chat_id


# ✅ Fetch chat by ID
def get_chat_by_id(chat_id: str):
    chat = chat_collection.find_one({"chat_id": chat_id}, {"_id": 0})
    return chat


# ✅ Get all chats (latest first)
def get_all_chats():
    chats = list(chat_collection.find({}, {"_id": 0}).sort("timestamp", -1))
    return chats


# ✅ Clear all chat history
def clear_chat_history():
    chat_collection.delete_many({})
    return {"message": "All chat history cleared"}
