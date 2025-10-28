import React from 'react';
import { ExternalLink } from 'lucide-react';

export default function SchemeCard({ scheme }) {
  return (
    <div className="bg-gray-900 rounded-lg p-3 text-sm">
      <div className="flex items-start justify-between mb-2">
        <h4 className="font-semibold text-blue-300">{scheme.scheme_name || 'N/A'}</h4>
        <span className="text-xs bg-blue-900 px-2 py-1 rounded">
          Score: {scheme.score?.toFixed(2) || 'N/A'}
        </span>
      </div>
      
      {scheme.description && (
        <p className="text-gray-400 mb-2">{scheme.description}</p>
      )}
      
      {scheme.eligibility && (
        <p className="text-gray-400 mb-2">
          <strong>Eligibility:</strong> {scheme.eligibility}
        </p>
      )}
      
      {scheme.benefits && scheme.benefits.length > 0 && (
        <div className="text-gray-400 mb-2">
          <strong>Benefits:</strong>
          <ul className="list-disc list-inside ml-2">
            {scheme.benefits.map((benefit, idx) => (
              <li key={idx}>{benefit}</li>
            ))}
          </ul>
        </div>
      )}
      
      {scheme.application_procedure && (
        <p className="text-gray-400 mb-2">
          <strong>How to Apply:</strong> {scheme.application_procedure}
        </p>
      )}
      
      {scheme.application_link && (
        <a
          href={scheme.application_link}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 text-blue-400 hover:text-blue-300 mt-2"
        >
          Apply Here <ExternalLink size={14} />
        </a>
      )}
    </div>
  );
}