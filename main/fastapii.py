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

from App.Rag import RAGRetriever
from App.pytes import OCR_Pdf_Parser
from App.Chunkss import Chunking
from App.embeddings import Embed
from database.Vector_store import QdrantManager
from App.newsapi import fetch_GovtScheme_news 
from database.chatdb import save_chat, get_chat_by_id, get_all_chats, clear_chat_history

load_dotenv()

# =================== 🔑 Environment Setup ===================
qdrant_url = os.getenv("qdrant_url")
qdrant_apikey = os.getenv("qdrant_apikey")
gemini_key = os.getenv("Gemini_API_key")
genai.configure(api_key=gemini_key)

# =================== ✅ Model & Qdrant ===================
model = genai.GenerativeModel("gemini-2.5-pro")
collection_name = "msme_data"
qdrant = QdrantManager(url=qdrant_url, api_key=qdrant_apikey)

# =================== 🚀 FastAPI App ===================
app = FastAPI(title="Government Schemes Chatbot")

# =================== 📄 PDF Upload Endpoint ===================
@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        parser = OCR_Pdf_Parser(temp_path)
        pages = parser.Text_Extraction()
        ch = Chunking(pages, 300, 30)
        chunks = ch.chunk_text()

        ed = Embed(chunks)
        embeddings = ed.create_embeddings()

        vector_size = len(embeddings[0])
        qdrant.create_collection(collection_name, vector_size)
        qdrant.insert_embeddings(collection_name, chunks, embeddings)

        os.remove(temp_path)
        return JSONResponse({"status": "success", "total_chunks": len(chunks)})

    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


# =================== 💬 Ask Question Endpoint ===================
@app.post("/ask")
async def ask_question(
    query: str = Form(...),
    news_param: str = Form(None),
    chat__id: str = Form(None)
):
    """
    Answers user queries using RAG: retrieves from Qdrant + optional news context + Gemini reasoning.
    Also saves chat history in MongoDB.
    """
    try:
        # -------- Step 1: Retrieve from Qdrant --------
        retriever = RAGRetriever(qdrant_url, qdrant_apikey, collection_name)
        chunks = retriever.retrieve(query, top_k=3)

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
        else:
            parsed_schemes = []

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
        
        previous_conversation = ""
        if chat__id:
            chat_history = get_chat_by_id(chat__id)
            if chat_history:
                previous_conversation = (
                    f"Previous Conversation:\n"
                    f"User: {chat_history['query']}\n"
                    f"Bot: {chat_history['response']}\n"
                )
            else:
                previous_conversation = "No previous conversation found for this chat ID."
        else:
            previous_conversation = "No previous chat history provided."


        # -------- Step 3: System Prompt --------
        with open("Prompts/syss2.txt", "r", encoding="utf-8") as f:
            Sys_prompt = f.read()

        prompt = f"""
{Sys_prompt}

User Query:
{query}

Knowledge Base Context:
{kb_context}

chat History:
{previous_conversation}

News Context:
{news_context}

Now provide the final answer clearly mentioning whether it is based on the 'Knowledge Base' or 'News Context'.
"""

        # -------- Step 4: Generate bot response --------
        bot_answer = model.generate_content(prompt).text

        # -------- Step 5: Save chat in MongoDB --------
        Chat_ID = str(uuid.uuid4())
        db_save = save_chat(Chat_ID, query, bot_answer)

        # -------- Step 6: Return structured JSON --------
        return {
            "chat_id": Chat_ID,
            "query": query,
            "bot_response": bot_answer,
            "retrieved_schemes": parsed_schemes
        }

    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


# =================== 💾 Chat History Endpoints ===================
@app.get("/chat/{chat_id}")
def get_chat(chat_id: str):
    chat = get_chat_by_id(chat_id)
    if chat:
        return chat
    return {"error": "Chat not found"}

@app.get("/chats")
def get_all_chats_route():
    return get_all_chats()

@app.delete("/chats/clear")
def clear_all_chats_route():
    return clear_chat_history()
