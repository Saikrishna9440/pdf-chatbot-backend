import React, { useState, useRef, useEffect } from 'react';
import { Send, FileText } from 'lucide-react';
import Sidebar from './Sidebar';
import MessageBubble from './MessageBubble';
import ConnectionStatus from './ConnectionStatus';
import { api } from '../services/api';

export default function ChatInterface() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [currentChatId, setCurrentChatId] = useState('');
  const [chatIdInput, setChatIdInput] = useState('');
  const [newsParam, setNewsParam] = useState('');
  const [chatHistory, setChatHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  useEffect(() => {
    loadChatHistory();
  }, []);

  const loadChatHistory = async () => {
    setLoadingHistory(true);
    try {
      const data = await api.getAllChats();
      setChatHistory(Array.isArray(data) ? data : []);
    } catch (error) {
      console.error('Failed to load chat history:', error);
    } finally {
      setLoadingHistory(false);
    }
  };

  const loadChat = async (id) => {
    try {
      // `id` is a session_id (not a chat_id)
      const chats = await api.getChatById(id);
      if (chats && Array.isArray(chats)) {
        setChatIdInput(id);
        setCurrentChatId(id);
        // Map backend chat objects to message bubbles
        const mapped = chats.flatMap(chat => ([
          { role: 'user', content: chat.query },
          { role: 'assistant', content: chat.response, schemes: chat.schemes || [] }
        ]));
        setMessages(mapped);
      }
    } catch (error) {
      console.error('Failed to load chat:', error);
    }
  };
  // Handle new chat: clear state and start a new session
  useEffect(() => {
    window.onNewChat = () => {
      setMessages([]);
      setCurrentChatId('');
      setChatIdInput('');
    };
    return () => { window.onNewChat = null; };
  }, []);

  const handleSend = async () => {
    if (!input.trim()) return;

    const userMessage = { role: 'user', content: input };
    setMessages(prev => [...prev, userMessage]);
    setInput('');
    setLoading(true);

    try {
      const data = await api.askQuestion(input, newsParam, chatIdInput);
      // backend returns `session_id` and `chat_id`; keep using session_id for conversation
      if (data && data.session_id) {
        setChatIdInput(data.session_id);
        setCurrentChatId(data.session_id);
      }
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: data.bot_response,
        schemes: data.retrieved_schemes || []
      }]);
      loadChatHistory();
    } catch (error) {
      setMessages(prev => [...prev, {
        role: 'assistant',
        content: `Error: ${error.message}`
      }]);
    } finally {
      setLoading(false);
    }
  };

  const clearAllChats = async () => {
    if (!window.confirm('Are you sure you want to clear all chat history?')) return;
    
    try {
      await api.clearAllChats();
      setChatHistory([]);
      setMessages([]);
      setCurrentChatId('');
      setChatIdInput('');
    } catch (error) {
      console.error('Failed to clear chats:', error);
    }
  };

  return (
    <div className="flex h-screen bg-gray-900 text-gray-100">
      <Sidebar
        chatHistory={chatHistory}
        loadingHistory={loadingHistory}
        currentChatId={currentChatId}
        chatIdInput={chatIdInput}
        setChatIdInput={setChatIdInput}
        newsParam={newsParam}
        setNewsParam={setNewsParam}
        onLoadChat={loadChat}
        onClearAllChats={clearAllChats}
      />

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col">
        {/* Messages */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {messages.length === 0 && (
            <div className="flex items-center justify-center h-full text-gray-500">
              <div className="text-center">
                <FileText size={48} className="mx-auto mb-4 opacity-50" />
                <p className="text-xl">Ask about Government Schemes</p>
                <p className="text-sm mt-2">Upload PDFs or search the knowledge base</p>
                {currentChatId && (
                  <p className="text-xs mt-4 text-blue-400">
                    Current Chat: {currentChatId.slice(0, 8)}...
                  </p>
                )}
              </div>
            </div>
          )}

          {messages.map((msg, idx) => (
            <MessageBubble key={idx} message={msg} index={idx} />
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="bg-gray-800 rounded-2xl p-4">
                <div className="flex gap-2">
                  <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce"></div>
                  <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '0.1s' }}></div>
                  <div className="w-2 h-2 bg-blue-500 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></div>
                </div>
              </div>
            </div>
          )}
          
          <div ref={messagesEndRef} />
        </div>

        {/* Input Area */}
        <div className="border-t border-gray-800 p-4 bg-gray-900">
          <div className="max-w-4xl mx-auto flex gap-3">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyPress={(e) => e.key === 'Enter' && !e.shiftKey && handleSend()}
              placeholder="Ask about government schemes..."
              disabled={loading}
              className="flex-1 p-4 bg-gray-800 border border-gray-700 rounded-xl focus:border-blue-500 focus:outline-none disabled:opacity-50"
            />
            <button
              onClick={handleSend}
              disabled={loading || !input.trim()}
              className="px-6 bg-blue-600 hover:bg-blue-700 rounded-xl transition disabled:opacity-50 disabled:cursor-not-allowed"
            >
              <Send size={20} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}