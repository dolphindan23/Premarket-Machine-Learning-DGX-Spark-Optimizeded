#!/bin/bash
# PreMarketML Local Setup Script
# Run this on your local machine to set up the application

set -e

echo "================================================"
echo "PreMarketML - Local Installation Script"
echo "================================================"
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
if [[ "$python_version" < "3.11" ]]; then
    echo "ERROR: Python 3.11+ required. Found: $python_version"
    exit 1
fi
echo "Python version: $python_version"

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r local_requirements.txt

# Check for .env file
if [ ! -f ".env" ]; then
    echo ""
    echo "================================================"
    echo "IMPORTANT: Environment Configuration Required"
    echo "================================================"
    echo ""
    echo "1. Copy .env.template to .env:"
    echo "   cp .env.template .env"
    echo ""
    echo "2. Edit .env and add your credentials:"
    echo "   - DATABASE_URL (PostgreSQL connection)"
    echo "   - ALPHA_VANTAGE_API_KEY (free at alphavantage.co)"
    echo "   - KAGGLE_USERNAME and KAGGLE_KEY (optional)"
    echo ""
    cp .env.template .env
    echo "Created .env from template - please edit it now!"
fi

# Create necessary directories
mkdir -p models saved_models data_cache

echo ""
echo "================================================"
echo "Setup Complete!"
echo "================================================"
echo ""
echo "To start the application:"
echo "  1. Activate venv: source venv/bin/activate"
echo "  2. Run app: streamlit run app.py --server.port 5000"
echo ""
echo "For batch processing (optional):"
echo "  python batch_worker.py --poll-interval 30"
echo ""
echo "Database setup:"
echo "  - Create a PostgreSQL database"
echo "  - Update DATABASE_URL in .env"
echo "  - Tables are auto-created on first run"
echo ""
