import sys, os, shutil, uuid
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import google.generativeai as genai
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime

# --- Local Imports ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from App.ragf import RAGRetriever
from App.pytes import OCR_Pdf_Parser
from App.Chunkss import Chunking
from App.embeddings import Embed
from database.dbfil import QdrantManager
from App.newsapi import fetch_GovtScheme_news
from database.chatdb import save_chat, get_chat_by_session, get_all_chats, clear_chat_history

# =================== Setup ===================
load_dotenv()
qdrant_url = os.getenv("qdrant_url")
qdrant_apikey = os.getenv("qdrant_apikey")
gemini_key = os.getenv("Gemini_API_key")
genai.configure(api_key=gemini_key)

model = genai.GenerativeModel("models/gemini-2.0-flash")
collection_name = "govt_schemes"
qdrant = QdrantManager(url=qdrant_url, api_key=qdrant_apikey)

app = FastAPI(title="Government Schemes Chatbot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =================== UPLOAD PDF ===================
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


# =================== ASK QUESTION ===================
@app.post("/ask")
async def ask_question(
    query: str = Form(...),
    session_id: str = Form(None),
    new_session: bool = Form(False)
):
    try:
        if not session_id or new_session:
            session_id = str(uuid.uuid4())

        # --- Step 1: Let Gemini decide which PDF source to use ---
        classify_source_prompt = f"""
You are a classifier that decides which PDF document is most relevant for answering a user's question.
There are two PDF sources available:
1. "temp_Telangana.pdf" — contains information about *Telangana Government Schemes*.
2. "temp_central.pdf" — contains information about *Central Government Schemes*.

Based only on the meaning of the user's question, decide which source is most relevant if the question is about telangana or central government schemes respectively.
then give the source as "temp_Telangana.pdf" or if the query is related to central government then give source as "temp_central.pdf", if it requires both pdf's then give "Both":
answer with only one of the following formats:
- temp_Telangana.pdf
- temp_central.pdf
-if both are needed give both

User Query: {query}
"""
        classification = model.generate_content(classify_source_prompt).text.strip()
        print(f"[LLM Source Classification] → {classification}")

        # Default to both if unclear
        if "temp_Telangana.pdf" in classification:
            selected_source = "temp_Telangana.pdf"
        elif "temp_central.pdf" in classification:
            selected_source = "temp_central.pdf"
        else:
            selected_source = "BOTH"

        # --- Step 2: Retrieve from Qdrant based on classification ---
        retriever = RAGRetriever(qdrant_url, qdrant_apikey, collection_name)

        if selected_source == "BOTH":
            chunks = retriever.retrieve(query, top_k=5)
        else:
            chunks = retriever.retrieve(query, top_k=5, filters={"source": selected_source})

        parsed_schemes, kb_context_texts = [], []
        for chunk in chunks:
            parsed_schemes.append({
                "scheme_name": chunk.get("scheme_name"),
                "scheme_type": chunk.get("scheme_type"),
                "score": chunk.get("score"),
                "source": chunk.get("source"),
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
                "application_link": chunk.get("application_link"),
            })
            kb_context_texts.append(chunk.get("text", ""))

        kb_context = "\n\n".join(kb_context_texts) or "No relevant data found in KB."

        # --- Step 3: Retrieve Previous Conversation ---
        previous_conversation = ""
        chat_history = get_chat_by_session(session_id, limit=5)
        if chat_history:
            for chat in reversed(chat_history):
                previous_conversation += f"User: {chat['query']}\nJerry: {chat['response']}\n"

        # --- Step 4: Check if News Needed ---
        classify_prompt = f"""
If the user's query involves latest or recent updates, respond:
NEWS_TOPIC:<topic>
Otherwise, return:
NO_NEWS

User Query: {query}
Previous conversation:
{previous_conversation}
"""
        classify_response = model.generate_content(classify_prompt).text.strip()
        news_context = "No news context used."

        if classify_response.startswith("NEWS_TOPIC:"):
            topic = classify_response.replace("NEWS_TOPIC:", "").strip()
            news_data = fetch_GovtScheme_news(topic)
            if news_data.get("news"):
                news_context = "\n\n".join([
                    f"Title: {n['title']}\nDescription: {n['description']}\nURL: {n['url']}"
                    for n in news_data["news"]
                ])
            else:
                news_context = "No relevant news found."

        # --- Step 5: Generate Final Answer ---
        with open("backend/Backend/Prompts/syss2.txt", "r", encoding="utf-8") as f:
            Sys_prompt = f.read()

        final_prompt = f"""
{Sys_prompt}

User Query:
{query}

Knowledge Base Context:
{kb_context}

Chat History:
{previous_conversation}

News Context:
{news_context}

Instructions:
- Use Knowledge Base unless latest updates are required.
- Mention which source was used ({selected_source}).
- Be conversational and concise.
"""

        bot_answer = model.generate_content(final_prompt).text

        # --- Save Chat ---
        chat_id = str(uuid.uuid4())
        save_chat(session_id, chat_id, query, bot_answer)

        return {
            "session_id": session_id,
            "chat_id": chat_id,
            "query": query,
            "classified_source": selected_source,
            "bot_response": bot_answer,
            "retrieved_schemes": parsed_schemes,
        }

    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=500)


# =================== CHAT HISTORY ROUTES ===================
@app.get("/chat/{session_id}")
def get_chat(session_id: str):
    try:
        chats = get_chat_by_session(session_id)
        if not chats:
            return {"error": "No chat found for this session"}
        return {"session_id": session_id, "chats": chats}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/chats")
def get_all_chats_route():
    try:
        return get_all_chats()
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.delete("/chats/clear")
def clear_all_chats_route():
    try:
        return clear_chat_history()
    except Exception as e:
        return {"status": "error", "message": str(e)}
