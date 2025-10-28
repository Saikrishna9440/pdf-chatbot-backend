import React, { useState, useEffect } from 'react';
import { Wifi, WifiOff } from 'lucide-react';
import { api } from '../services/api';

export default function ConnectionStatus() {
  const [isConnected, setIsConnected] = useState(null);
  const [checking, setChecking] = useState(true);

  useEffect(() => {
    checkConnection();
    // Check connection every 30 seconds
    const interval = setInterval(checkConnection, 30000);
    return () => clearInterval(interval);
  }, []);

  const checkConnection = async () => {
    setChecking(true);
    const connected = await api.testConnection();
    setIsConnected(connected);
    setChecking(false);
  };

  if (checking && isConnected === null) {
    return (
      <div className="fixed top-4 right-4 bg-gray-800 border border-gray-700 rounded-lg px-4 py-2 flex items-center gap-2 text-sm">
        <div className="w-2 h-2 bg-yellow-500 rounded-full animate-pulse"></div>
        <span className="text-gray-300">Checking connection...</span>
      </div>
    );
  }

  if (isConnected === false) {
    return (
      <div className="fixed top-4 right-4 bg-red-900 border border-red-700 rounded-lg px-4 py-2 flex items-center gap-2 text-sm">
        <WifiOff size={16} className="text-red-400" />
        <span className="text-red-200">Backend disconnected</span>
        <button
          onClick={checkConnection}
          className="ml-2 text-xs bg-red-800 hover:bg-red-700 px-2 py-1 rounded"
        >
          Retry
        </button>
      </div>
    );
  }

  if (isConnected === true) {
    return (
      <div className="fixed top-4 right-4 bg-green-900 border border-green-700 rounded-lg px-4 py-2 flex items-center gap-2 text-sm">
        <Wifi size={16} className="text-green-400" />
        <span className="text-green-200">Connected to backend</span>
      </div>
    );
  }

  return null;
}