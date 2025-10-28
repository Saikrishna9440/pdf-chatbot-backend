# Government Schemes Chatbot - Frontend

A modern, ChatGPT-like interface for querying government schemes using AI-powered RAG (Retrieval-Augmented Generation).

## 🚀 Features

- **Interactive Chat Interface** - Clean, modern UI similar to ChatGPT
- **PDF Upload** - Upload government scheme PDFs for knowledge base
- **Chat History** - View and load previous conversations
- **News Integration** - Optionally search for latest news about schemes
- **Scheme Details** - View detailed information about retrieved schemes
- **Dark Mode** - Easy on the eyes dark theme

## 📋 Prerequisites

- Node.js (v14 or higher)
- npm or yarn
- FastAPI backend running on `http://localhost:8000`

## 🛠️ Installation

1. **Clone the repository** (if not already done)
   ```bash
   cd frontend
   ```

2. **Install dependencies**
   ```bash
   npm install
   ```

3. **Start the development server**
   ```bash
   npm start
   ```

4. **Open your browser**
   Navigate to `http://localhost:3000`

## 📁 Project Structure

```
frontend/
├── public/
│   ├── index.html          # HTML template
│   └── favicon.ico         # App icon
├── src/
│   ├── components/
│   │   ├── ChatInterface.jsx    # Main chat container
│   │   ├── Sidebar.jsx          # Left sidebar with history
│   │   ├── MessageBubble.jsx    # Individual message component
│   │   └── SchemeCard.jsx       # Scheme details card
│   ├── services/
│   │   └── api.js              # API service layer
│   ├── utils/
│   │   └── dateFormatter.js    # Date formatting utility
│   ├── App.jsx                 # Root component
│   ├── App.css                 # App styles
│   ├── index.js               # Entry point
│   └── index.css              # Global styles
├── package.json               # Dependencies
├── tailwind.config.js         # Tailwind configuration
└── postcss.config.js          # PostCSS configuration
```

## 🔧 Configuration

### API Base URL
If your FastAPI backend runs on a different URL, update it in:
```javascript
// src/services/api.js
const API_BASE = 'http://your-backend-url:port';
```

### CORS Setup
Make sure your FastAPI backend has CORS enabled for the frontend URL:
```python
# In your FastAPI app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Add your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

## 📦 Available Scripts

- `npm start` - Start development server
- `npm build` - Build for production
- `npm test` - Run tests
- `npm eject` - Eject from Create React App (irreversible)

## 🎨 Styling

This project uses:
- **Tailwind CSS** - Utility-first CSS framework
- **Lucide React** - Beautiful icon library
- **Custom scrollbar** - Styled scrollbars for better UX

## 🔗 API Endpoints Used

- `POST /ask` - Send questions to the chatbot
- `POST /upload-pdf` - Upload PDF documents
- `GET /chats` - Get all chat history
- `GET /chat/{chat_id}` - Get specific chat
- `DELETE /chats/clear` - Clear all chat history

## 🎯 Usage

1. **Ask Questions**: Type your question in the input field and press Enter
2. **Upload PDFs**: Click "Upload PDF" button to add documents to the knowledge base
3. **Optional Parameters**:
   - Enter a Chat ID to continue an existing conversation
   - Add news search keywords for latest updates
4. **View History**: Click on any previous chat in the sidebar to load it
5. **View Schemes**: Click on "Retrieved Schemes" to see detailed information

## 🐛 Troubleshooting

### Connection Errors
- Make sure FastAPI backend is running on `http://localhost:8000`
- Check CORS configuration in backend
- Verify network connectivity

### Upload Issues
- Ensure PDF files are valid
- Check file size limits on backend
- Verify upload endpoint is accessible

### Chat History Not Loading
- Check MongoDB connection in backend
- Verify `/chats` endpoint is working
- Check browser console for errors

## 📝 Development Notes

- The app uses React functional components with Hooks
- State management is handled locally (no Redux)
- API calls are centralized in `services/api.js`
- All styling uses Tailwind utility classes
- Component structure follows atomic design principles

## 🔒 Security Notes

For production deployment:
- Update CORS settings to specific domain
- Add authentication/authorization
- Implement rate limiting
- Use environment variables for API URLs
- Enable HTTPS

## 📄 License

This project is part of the Government Schemes Chatbot system.

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## 📞 Support

For issues or questions, please check the backend API documentation or contact the development team.