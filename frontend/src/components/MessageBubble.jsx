import React, { useState } from 'react';
import { ChevronDown } from 'lucide-react';
import SchemeCard from './SchemeCard';

export default function MessageBubble({ message, index }) {
  const [showSchemes, setShowSchemes] = useState(false);

  return (
    <div className={`flex ${message.role === 'user' ? 'justify-end' : 'justify-start'}`}>
      <div className={`max-w-3xl ${message.role === 'user' ? 'bg-blue-600' : 'bg-gray-800'} rounded-2xl p-4`}>
        <div className="whitespace-pre-wrap">{message.content}</div>
        
        {message.schemes && message.schemes.length > 0 && (
          <div className="mt-4 border-t border-gray-700 pt-4">
            <button
              onClick={() => setShowSchemes(!showSchemes)}
              className="flex items-center gap-2 text-blue-400 hover:text-blue-300 text-sm font-medium mb-2"
            >
              <ChevronDown size={16} className={`transition-transform ${showSchemes ? 'rotate-180' : ''}`} />
              {message.schemes.length} Retrieved Scheme{message.schemes.length > 1 ? 's' : ''}
            </button>
            
            {showSchemes && (
              <div className="space-y-3 mt-3">
                {message.schemes.map((scheme, idx) => (
                  <SchemeCard key={idx} scheme={scheme} />
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}