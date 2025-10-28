import sys
import os
import shutil
import json
import uuid
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from datetime import datetime
import google.generativeai as genai



# --- Local Imports ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from App.embeddings import EmbedAndSave
from App.Rag import RAGRetriever
from App.newsapi import fetch_GovtScheme_news
from database.Vector_store import QdrantManager
from database.chatdb import save_chat, get_chat_by_id, get_all_chats, clear_chat_history

# =================== 🔑 Environment Setup ===================
load_dotenv()
QDRANT_URL = os.getenv("qdrant_url")
QDRANT_API_KEY = os.getenv("qdrant_apikey")
GEMINI_KEY = os.getenv("Gemini_API_key")
genai.configure(api_key=GEMINI_KEY)

# =================== ✅ Model & Qdrant Setup ===================
model = genai.GenerativeModel("gemini-2.5-pro")
collection_name = "msme_data"
qdrant = QdrantManager(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# =================== 🚀 FastAPI App ===================
app = FastAPI(title="Government Schemes Chatbot")

# =================== 📄 PDF/JSON Upload Endpoint ===================
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Uploads a PDF or JSON file, generates embeddings, and stores them in Qdrant.
    """
    try:
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        embedder = EmbedAndSave()

        # --- If file is JSON ---
        if file.filename.lower().endswith(".json"):
            with open(temp_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)

            records = embedder.create_embeddings_from_json(json_data)
            vector_size = len(records[0]["embedding"])
            qdrant.create_collection(collection_name, vector_size)
            qdrant.upsert_embeddings(collection_name, records)

            os.remove(temp_path)
            return JSONResponse({
                "status": "success",
                "file_type": "JSON",
                "total_records": len(records)
            })

        # --- If file is PDF ---
        elif file.filename.lower().endswith(".pdf"):
            records = embedder.create_embeddings_from_pdf(temp_path)
            vector_size = len(records[0]["embedding"])
            qdrant.create_collection(collection_name, vector_size)
            qdrant.upsert_embeddings(collection_name, records)

            os.remove(temp_path)
            return JSONResponse({
                "status": "success",
                "file_type": "PDF",
                "total_chunks": len(records)
            })

        else:
            os.remove(temp_path)
            return JSONResponse(
                {"status": "error", "message": "Unsupported file format. Please upload a PDF or JSON."},
                status_code=400
            )

    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


# =================== 💬 Ask Question Endpoint ===================
chat_history = []

@app.post("/ask")
async def ask_question(
    query: str = Form(...),
    news_param: str = Form(None),
):
    """
    Answers user queries using RAG: retrieves from Qdrant + optional news context + Gemini reasoning.
    Also saves chat history in memory.
    """
    try:
        # -------- Step 1: Retrieve from Qdrant --------
        retriever = RAGRetriever(QDRANT_URL, QDRANT_API_KEY, collection_name)
        chunks = retriever.retrieve(query, top_k=5)

        parsed_schemes = []
        if chunks:
            for chunk in chunks:
                parsed_schemes.append({
                    "scheme_name": chunk.get("scheme_name"),
                    "scheme_type": chunk.get("scheme_type"),
                    "score": chunk.get("score"),
                    "description": chunk.get("description"),
                    "eligibility": chunk.get("eligibility"),
                    "benefits": chunk.get("benefits") or [],
                    "application_procedure": chunk.get("application_procedure"),
                    "objective": chunk.get("objective"),
                    "year": chunk.get("year"),
                    "page_number": chunk.get("page_number"),
                    "text": chunk.get("text"),
                    "regions_focus": chunk.get("regions_focus"),
                    "assistance_type": chunk.get("assistance_type"),
                    "application_link": chunk.get("application_link")
                })

        kb_context = "\n\n".join(
            [chunk.get("text", "") for chunk in chunks]
        ) if chunks else "No relevant data found in knowledge base."

        # -------- Step 2: Fetch news if provided --------
        if news_param:
            news_data = fetch_GovtScheme_news(news_param)
            news_context = "\n\n".join([
                f"Title: {n['title']}\nDescription: {n['description']}\nSource: {n['source']}\nURL: {n['url']}"
                for n in news_data.get("news", [])
            ]) if news_data.get("news") else "No relevant news found."
        else:
            news_context = "No news context provided."

        # -------- Step 3: System Prompt --------
        with open("Prompts/syss2.txt", "r", encoding="utf-8") as f:
            Sys_prompt = f.read()

        prompt = f"""
{Sys_prompt}

User Query:
{query}

Knowledge Base Context:
{kb_context}

News Context:
{news_context}

Now provide the final answer clearly mentioning whether it is based on the 'Knowledge Base' or 'News Context'.
"""

        # -------- Step 4: Build history for Gemini --------
        # Gemini expects lowercase roles only: 'user' and 'model'
        gemini_history = [
            {"role": msg["role"].lower(), "parts": msg["parts"]}
            for msg in chat_history
            if msg["role"].lower() in ["user", "model"]
        ]

        chat_session = model.start_chat(history=gemini_history)
        bot_answer = chat_session.send_message(prompt).text

        # -------- Step 5: Save chat in memory --------
        chat_history.append({"role": "user", "parts": [query]})
        chat_history.append({"role": "model", "parts": [bot_answer]})
        if len(chat_history) > 30:
            del chat_history[:10] # Keep only the last 10 messages
            
        print("Chat history:", chat_history)

        # -------- Step 6: Return response --------
        return {
            "query": query,
            "bot_response": bot_answer,
            "retrieved_schemes": parsed_schemes
        }

    except Exception as e:
        return JSONResponse(
            {"status": "error", "message": str(e)},
            status_code=500
        )
@app.post("/clear_history")
async def clear():
        chat_history.clear()
        return {"status": "success", "message": "Chat history cleared."}
