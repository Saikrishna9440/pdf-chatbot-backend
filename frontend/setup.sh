#!/bin/bash

echo "🚀 Setting up Government Schemes Chatbot Frontend..."

# Check if Node.js is installed
if ! command -v node &> /dev/null
then
    echo "❌ Node.js is not installed. Please install Node.js first."
    exit 1
fi

echo "✓ Node.js version: $(node -v)"
echo "✓ npm version: $(npm -v)"

# Install dependencies
echo "📦 Installing dependencies..."
npm install

# Check if installation was successful
if [ $? -eq 0 ]; then
    echo "✅ Dependencies installed successfully!"
    echo ""
    echo "🎉 Setup complete!"
    echo ""
    echo "To start the development server, run:"
    echo "  npm start"
    echo ""
    echo "The app will open at http://localhost:3000"
    echo ""
    echo "⚠️  Make sure your FastAPI backend is running on http://localhost:8000"
else
    echo "❌ Installation failed. Please check the errors above."
    exit 1
fi