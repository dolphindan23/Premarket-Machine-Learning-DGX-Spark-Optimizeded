#!/bin/bash
# PreMarketML Launcher - Linux/Mac

# Load environment variables if .env exists
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run the Streamlit app
echo "Starting PreMarketML..."
echo "Open http://localhost:5000 in your browser"
echo ""
streamlit run app.py --server.port 5000 --server.headless true
