// Get API base URL from environment variable or use default
const API_BASE = process.env.REACT_APP_API_BASE_URL || 'http://localhost:8000';

export const api = {
  // 🧠 Ask question to chatbot
  // Signature matches frontend usage: (query, newsParam, sessionId)
  askQuestion: async (query, /* newsParam (unused) */ _newsParam = '', sessionId = '') => {
    try {
      const formData = new FormData();
      formData.append('query', query);

      // Backend expects `session_id` if provided
      if (sessionId && sessionId.trim()) {
        formData.append('session_id', sessionId);
      }

      const response = await fetch(`${API_BASE}/ask`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || 'Failed to get chatbot response');
      }

      return data;
    } catch (error) {
      console.error('API Error (askQuestion):', error);
      throw error;
    }
  },

  // 📄 Upload PDF file
  uploadPDF: async (file) => {
    try {
      const formData = new FormData();
      formData.append('file', file);

      const response = await fetch(`${API_BASE}/upload-pdf`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || 'Failed to upload PDF');
      }

      return data;
    } catch (error) {
      console.error('API Error (uploadPDF):', error);
      throw error;
    }
  },

  // 💬 Fetch all chats for a session ID (entire session)
  getChatById: async (sessionId) => {
    try {
      const response = await fetch(`${API_BASE}/chat/${sessionId}`, {
        method: 'GET',
      });

      const data = await response.json();

      if (!response.ok || data.error) {
        throw new Error(data.error || 'Failed to fetch chat by session');
      }

      // backend returns { session_id, chats: [...] }
      if (data.chats && Array.isArray(data.chats) && data.chats.length > 0) {
        // Return all chats in ascending order (oldest first)
        return data.chats.slice().sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp));
      }

      return [];
    } catch (error) {
      console.error('API Error (getChatById):', error);
      return [];
    }
  },

  // 🗂 Get all chat histories (for admin/debug)
  // Returns a flat array of the latest chat per session to align with the UI
  getAllChats: async () => {
    try {
      const response = await fetch(`${API_BASE}/chats`, {
        method: 'GET',
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error('Failed to fetch all chat histories');
      }

      // backend returns [{ session_id, chats: [...] }, ...]
      if (Array.isArray(data)) {
        // Map to latest chat per session
        const latestPerSession = data
          .map((s) => (s.chats && s.chats.length > 0 ? s.chats[s.chats.length - 1] : null))
          .filter(Boolean);
        return latestPerSession;
      }

      return [];
    } catch (error) {
      console.error('API Error (getAllChats):', error);
      return [];
    }
  },

  // 🗑 Clear all chat history
  clearAllChats: async () => {
    try {
      const response = await fetch(`${API_BASE}/chats/clear`, {
        method: 'DELETE',
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message || 'Failed to clear chat history');
      }

      return data;
    } catch (error) {
      console.error('API Error (clearAllChats):', error);
      throw error;
    }
  },

  // 🔌 Test connection
  testConnection: async () => {
    try {
      const response = await fetch(`${API_BASE}/chats`, { method: 'GET' });
      return response.ok;
    } catch (error) {
      console.error('Backend connection failed:', error);
      return false;
    }
  },
};
