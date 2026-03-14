#!/bin/bash
# Magic Market Buddy - Indian Stock Quant Analyzer
set -e
cd "$(dirname "$0")"

echo "🔮 Magic Market Buddy"
echo "====================="

if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required."
    exit 1
fi

if [ ! -d "venv" ]; then
    echo "📦 Setting up virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install -q -r requirements.txt

echo ""
echo "🚀 Starting server..."
echo ""

# Auto-open browser after a short delay
(sleep 3 && open http://localhost:8777) &

python3 main.py
