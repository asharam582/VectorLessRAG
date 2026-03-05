#!/bin/bash

# PageIndex Setup Script
# This script helps you quickly set up the PageIndex vectorless RAG framework

echo "=================================="
echo "🚀 PageIndex Setup Script"
echo "=================================="

# Check Python version
python3 --version

# Create .env file if it doesn't exist
if [ ! -f .env ]; then
    echo ""
    echo "📝 Creating .env file from template..."
    cp .env.example .env
    echo "✓ .env file created"
    echo ""
    echo "⚠️  IMPORTANT: Edit .env and configure:"
    echo "   - LLM_PROVIDER (ollama or azure)"
    echo "   - PAGEINDEX_API_KEY"
    echo "   - LLM credentials"
else
    echo "✓ .env file already exists"
fi

# Install dependencies
echo ""
echo "📦 Installing Python dependencies..."
pip install -q pageindex python-dotenv openai requests

# Check if Ollama is needed
if grep -q "LLM_PROVIDER=ollama" .env 2>/dev/null; then
    echo ""
    echo "🤖 Ollama configuration detected"
    echo "   Make sure to:"
    echo "   1. Install Ollama from https://ollama.ai"
    echo "   2. Run: ollama pull mistral"
    echo "   3. Start: ollama serve"
fi

echo ""
echo "=================================="
echo "✅ Setup Complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Edit .env file with your configuration"
echo "2. Run: python main.py"
echo ""
