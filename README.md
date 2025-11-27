# Government Schemes Chatbot (RAG-Powered)

A robust question-answering chatbot for Indian Government Schemes, leveraging Retrieval-Augmented Generation (RAG), Sentence Transformers, and Google Gemini (Generative AI) with PDF ingestion and FastAPI interface.

---

## Overview
This chatbot answers questions about Indian Government Schemes based on the content of uploaded PDF documents. It utilizes chunking and embedding of PDF data, stores/retrieves relevant content using Qdrant (vector DB), and responds using Gemini-powered generation—ensuring responses are strictly grounded in provided material.

## Features
- Ingest any policy/govt document in PDF format
- Chunking and embedding of text (Sentence Transformers)
- Vector storage and retrieval via Qdrant
- Accurate, context-based answers using RAG and Gemini
- FastAPI-powered REST endpoints for document upload & query
- Customizable system and user prompt templates

## Project Structure
```
ChatBot/
├── App/
│   ├── Chunkss.py       # Chunking logic
│   ├── embeddings.py    # Embedding generation (SentenceTransformers)
│   ├── PdfExtraction.py # PDF parsing/cleaning
│   ├── Rag.py           # Retrieval-augmented generation logic
│   └── __init__.py
├── database/
│   ├── Vector_store.py  # Qdrant management
│   ├── qdtest.py
│   └── __init__.py
├── main/
│   ├── Main.py          # CLI interface for upload/QA
│   └── fastapi_web.py   # FastAPI app endpoints
├── Prompts/
│   ├── prompts.txt/sample.txt/system_prompt # Prompt templates
├── requirements.txt     # pip dependencies
├── pyproject.toml       # Python project metadata
├── README.md
└── uv.lock
```

## Installation
1. **Clone the repository:**
   ```bash
   git clone <this_repo_url>
   cd ChatBot
   ```
2. **Install dependencies:**
   - You can use pip:
     ```bash
     pip install -r requirements.txt
     ```
   - Optional: manage with `pyproject.toml` in your Python environment
3. **Set up environment variables:**
   - Copy `.env.example` (if exists) to `.env` and set the following:
     - `qdrant_url`: Your running Qdrant instance URL
     - `qdrant_apikey`: Qdrant API key (if needed)
     - `Gemini_API_key`: Your Google Generative AI API key

## Usage

### CLI Usage
Interactively ingest PDFs and ask questions from the terminal:
```bash
python main/Main.py
```
- Upload a PDF when prompted
- Ask questions directly in the console

### API Usage (FastAPI)
Run the FastAPI web server and interact programmatically (e.g., via Postman, curl, or a frontend):
```bash
uvicorn main.fastapi_web:app --reload
```
- **POST** `/upload-pdf` (Upload PDF document)
- **POST** `/ask` (`query` param: the question to ask)

Example curl request:
```bash
curl -X POST "http://localhost:8000/upload-pdf" -F "file=@yourdoc.pdf"
curl -X POST "http://localhost:8000/ask" -F "query=Your question here"
```

## Prompt Files
- `Prompts/system_prompt` - Foundation prompt for QA character/behavior
- `Prompts/prompts.txt` - Prompting strategies/examples
- `Prompts/sample.txt` - Example question/answer runs

## Environment Configuration
Set the following variables in a `.env` file at the root:
```
qdrant_url=<your-qdrant-instance-url>
qdrant_apikey=<your-qdrant-api-key>
Gemini_API_key=<your-google-generativeai-key>
```

## Dependencies
Main Python dependencies (see `requirements.txt` / `pyproject.toml`):
- fastapi
- uvicorn
- sentence-transformers
- qdrant-client
- pymupdf
- google-generativeai
- numpy
- python-dotenv
- torch, torchvision, torchaudio
- streamlit (optional UI)

## Notes
- Make sure Qdrant instance is accessible/configured before running.
- Gemini (GenerativeAI) requires valid API access.
- Handles only PDF input for now.

---

*For any issues or contributions, please open an issue or pull request!*
