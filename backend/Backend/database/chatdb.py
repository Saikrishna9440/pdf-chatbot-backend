from pymongo import MongoClient
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME")
COLLECTION_NAME = os.getenv("COLLECTION_NAME")

client = MongoClient(MONGO_URI)
db = client[DB_NAME]
chat_collection = db[COLLECTION_NAME]

# ✅ Save a chat message
def save_chat(session_id, chat_id, user_query, bot_response):
    chat_data = {
        "session_id": session_id,
        "chat_id": chat_id,
        "query": user_query,
        "response": bot_response,
        "timestamp": datetime.utcnow()
    }
    chat_collection.insert_one(chat_data)
    return chat_id


# ✅ Fetch all chats for a specific session ID (latest first)
def get_chat_by_session(session_id, limit=0):
    query = {"session_id": session_id}
    chats_cursor = chat_collection.find(query, {"_id": 0}).sort("timestamp", -1)
    if limit:
        chats_cursor = chats_cursor.limit(limit)
    return list(chats_cursor)



# ✅ Get all chats from all sessions (grouped by session_id)
def get_all_chats():
    sessions = {}
    all_chats = list(chat_collection.find({}, {"_id": 0}).sort("timestamp", 1))

    for chat in all_chats:
        sid = chat["session_id"]
        if sid not in sessions:
            sessions[sid] = []
        sessions[sid].append(chat)

    return [{"session_id": sid, "chats": sessions[sid]} for sid in sessions]


# ✅ Clear all chat history
def clear_chat_history():
    chat_collection.delete_many({})
    return {"message": "All chat history cleared"}
