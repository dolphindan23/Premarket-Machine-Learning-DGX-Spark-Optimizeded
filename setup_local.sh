#!/bin/bash
# PreMarketML - Local Installation Script
# Simple one-step setup for running PreMarketML locally
#
# Usage: ./setup_local.sh

set -e

echo "══════════════════════════════════════════════════════════════"
echo "  PreMarketML - Local Installation"
echo "══════════════════════════════════════════════════════════════"
echo ""

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# Check Python version
echo "Checking Python..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}ERROR: Python 3 not found. Please install Python 3.11+${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)

if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 11 ]); then
    echo -e "${RED}ERROR: Python 3.11+ required. Found: $PYTHON_VERSION${NC}"
    exit 1
fi
echo -e "${GREEN}✓${NC} Python $PYTHON_VERSION"

# Check for GPU (informational only)
echo ""
echo "Checking GPU..."
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    echo -e "${GREEN}✓${NC} GPU detected: $GPU_NAME"
else
    echo -e "${YELLOW}!${NC} No NVIDIA GPU detected - will use CPU mode"
fi

# Create virtual environment
echo ""
echo "Setting up Python environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✓${NC} Created virtual environment"
else
    echo -e "${YELLOW}!${NC} Virtual environment already exists"
fi

# Activate and install dependencies
source venv/bin/activate
echo "Installing dependencies (this may take a few minutes)..."
pip install --upgrade pip -q
pip install -r local_requirements.txt -q
echo -e "${GREEN}✓${NC} Dependencies installed"

# Create directories
mkdir -p models saved_models data_cache reports bundles
echo -e "${GREEN}✓${NC} Created data directories"

# Create .env if needed
if [ ! -f ".env" ]; then
    cat > .env << 'EOF'
# PreMarketML Local Configuration
# Add your API keys below (all optional)

# Alpha Vantage - Free API key for stock data
# Get one at: https://www.alphavantage.co/support/#api-key
ALPHAVANTAGE_API_KEY=

# Kaggle - For downloading datasets (optional)
# Get credentials at: https://www.kaggle.com/account
KAGGLE_USERNAME=
KAGGLE_KEY=

# OpenAI - For AI-powered features (optional)
# OPENAI_API_KEY=sk-...

# Ollama backends for local LLM (optional)
# OLLAMA_THOR_URL=http://localhost:11434
# OLLAMA_GPU_SERV_URL=http://localhost:11434
EOF
    echo -e "${GREEN}✓${NC} Created .env template"
else
    echo -e "${YELLOW}!${NC} .env already exists"
fi

echo ""
echo "══════════════════════════════════════════════════════════════"
echo -e "  ${GREEN}Installation Complete!${NC}"
echo "══════════════════════════════════════════════════════════════"
echo ""
echo "To start PreMarketML:"
echo ""
echo "  1. Activate the environment:"
echo "     source venv/bin/activate"
echo ""
echo "  2. (Optional) Add API keys to .env:"
echo "     nano .env"
echo ""
echo "  3. Start the app:"
echo "     streamlit run app.py --server.port 5000"
echo ""
echo "  Or start everything (app + batch worker):"
echo "     python start_all.py"
echo ""
echo "══════════════════════════════════════════════════════════════"
