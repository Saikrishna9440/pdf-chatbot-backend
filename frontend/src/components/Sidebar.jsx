import React, { useRef, useState } from 'react';
import { Upload, MessageSquare } from 'lucide-react';
import { api } from '../services/api';
import { formatDate } from '../utils/dateFormatter';

export default function Sidebar({
  chatHistory,
  loadingHistory,
  currentChatId,
  onLoadChat,
  onClearAllChats
}) {
  const fileInputRef = useRef(null);
  const [uploadStatus, setUploadStatus] = useState('');

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setUploadStatus('Uploading...');

    try {
      const data = await api.uploadPDF(file);
      setUploadStatus(`✓ Uploaded ${data.total_chunks} chunks successfully`);
      setTimeout(() => setUploadStatus(''), 3000);
    } catch (error) {
      setUploadStatus(`✗ Upload failed: ${error.message}`);
    }
  };

  return (
    <div className="w-72 bg-gray-950 border-r border-gray-800 flex flex-col">
      <div className="p-4 border-b border-gray-800 flex items-center justify-between">
        <h1 className="text-xl font-bold mb-4 text-blue-400">Gov Schemes AI</h1>
        <button
          className="ml-2 px-3 py-1 bg-blue-600 hover:bg-blue-700 rounded text-xs text-white"
          onClick={() => {
            if (typeof window !== 'undefined' && window.onNewChat) window.onNewChat();
          }}
          id="new-chat-btn"
        >
          New Chat
        </button>
      </div>

      {/* Chat History */}
      <div className="flex-1 overflow-y-auto p-4">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-sm font-semibold text-gray-400">Chat History</h2>
          {chatHistory.length > 0 && (
            <button
              onClick={onClearAllChats}
              className="text-xs text-red-400 hover:text-red-300"
            >
              Clear All
            </button>
          )}
        </div>
        
        {loadingHistory ? (
          <p className="text-sm text-gray-500">Loading...</p>
        ) : chatHistory.length === 0 ? (
          <p className="text-sm text-gray-500">No chat history yet</p>
        ) : (
          <div className="space-y-2">
            {chatHistory.map((chat) => (
              <button
                key={chat.session_id}
                onClick={() => onLoadChat(chat.session_id)}
                className={`w-full text-left p-3 rounded-lg transition ${
                  currentChatId === chat.session_id
                    ? 'bg-gray-800 border border-blue-500'
                    : 'bg-gray-900 hover:bg-gray-800'
                }`}
              >
                <div className="flex items-start gap-2">
                  <MessageSquare size={16} className="mt-1 flex-shrink-0 text-gray-400" />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm truncate">{chat.query}</p>
                    <p className="text-xs text-gray-500 mt-1">
                      {formatDate(chat.timestamp)}
                    </p>
                  </div>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>

      {/* Bottom Section */}
      <div className="p-4 border-t border-gray-800 space-y-3">
        <div>
          <input
            type="file"
            ref={fileInputRef}
            onChange={handleFileUpload}
            accept=".pdf"
            className="hidden"
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-2 w-full p-3 bg-gray-800 hover:bg-gray-700 rounded-lg transition text-sm"
          >
            <Upload size={16} />
            <span>Upload PDF</span>
          </button>
          {uploadStatus && (
            <p className="text-xs mt-2 text-gray-400">{uploadStatus}</p>
          )}
        </div>
      </div>
    </div>
  );
}
