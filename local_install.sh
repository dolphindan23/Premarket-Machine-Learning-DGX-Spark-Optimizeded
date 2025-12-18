#!/bin/bash
# PreMarketML Local Installation Script
# Automated setup for local DGX Spark or GPU server installation

set -e

echo "╔════════════════════════════════════════════════════════════╗"
echo "║        PreMarketML Local Installation Script               ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check for required tools
check_command() {
    if command -v $1 &> /dev/null; then
        echo -e "${GREEN}✓${NC} $1 found"
        return 0
    else
        echo -e "${RED}✗${NC} $1 not found"
        return 1
    fi
}

echo "Checking prerequisites..."
echo ""

# Check Python
if check_command python3; then
    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
    echo "  Python version: $PYTHON_VERSION"
else
    echo -e "${RED}Python 3 is required. Please install Python 3.11+${NC}"
    exit 1
fi

# Check for conda or pip
USE_CONDA=false
if check_command conda; then
    USE_CONDA=true
    echo "  Using Conda for environment management"
else
    echo "  Conda not found, will use pip"
    check_command pip3 || check_command pip
fi

# Check PostgreSQL
if check_command psql; then
    echo "  PostgreSQL client found"
else
    echo -e "${YELLOW}!${NC} PostgreSQL client not found - database setup may require manual configuration"
fi

# Check for NVIDIA GPU
echo ""
echo "Checking GPU availability..."
if check_command nvidia-smi; then
    echo "  GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
else
    echo -e "${YELLOW}!${NC} No NVIDIA GPU detected - will use CPU mode"
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Create environment
if $USE_CONDA; then
    echo "Creating Conda environment from environment.yml..."
    
    if conda env list | grep -q "premarketml"; then
        echo -e "${YELLOW}Environment 'premarketml' already exists.${NC}"
        read -p "Do you want to update it? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            conda env update -f environment.yml
        fi
    else
        conda env create -f environment.yml
    fi
    
    echo ""
    echo -e "${GREEN}Conda environment created!${NC}"
    echo "Activate with: conda activate premarketml"
else
    echo "Creating pip virtual environment..."
    
    if [ -d "venv" ]; then
        echo -e "${YELLOW}Virtual environment already exists.${NC}"
    else
        python3 -m venv venv
    fi
    
    echo "Installing dependencies..."
    source venv/bin/activate
    pip install -r local_requirements.txt
    
    echo ""
    echo -e "${GREEN}Virtual environment created!${NC}"
    echo "Activate with: source venv/bin/activate"
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Create .env file if it doesn't exist
if [ ! -f ".env" ]; then
    echo "Creating .env file template..."
    cat > .env << 'EOF'
# PreMarketML Environment Configuration
# Fill in your API keys and secrets below

# Database (PostgreSQL)
DATABASE_URL=postgresql://premarketml_user:your_password@localhost:5432/premarketml

# API Keys
ALPHAVANTAGE_API_KEY=
KAGGLE_USERNAME=
KAGGLE_KEY=

# Session Secret (generate a random string)
SESSION_SECRET=change_me_to_random_string

# Optional: OpenAI for AI-powered features
# OPENAI_API_KEY=sk-...

# Optional: Stripe for payments
# STRIPE_SECRET_KEY=sk_test_...
# STRIPE_WEBHOOK_SECRET=whsec_...

# Optional: Remote Compute Server
# REMOTE_COMPUTE_URL=https://your-tunnel.trycloudflare.com
# REMOTE_COMPUTE_TOKEN=your_secret_token

# Optional: Ollama Backends
# OLLAMA_THOR_URL=http://thor.local:11434
# OLLAMA_GPU_SERV_URL=http://gpuserver.local:11434
EOF
    echo -e "${GREEN}Created .env file template${NC}"
    echo "Please edit .env with your API keys"
else
    echo ".env file already exists, skipping..."
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo ""

# Database setup prompt
echo "Database Setup"
echo ""
read -p "Do you want to set up the PostgreSQL database now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "Please run the following commands in PostgreSQL:"
    echo ""
    echo -e "${YELLOW}sudo -u postgres psql${NC}"
    echo ""
    echo "Then in the psql shell:"
    echo ""
    cat << 'EOF'
CREATE DATABASE premarketml;
CREATE USER premarketml_user WITH PASSWORD 'your_secure_password';
GRANT ALL PRIVILEGES ON DATABASE premarketml TO premarketml_user;
\c premarketml
GRANT ALL ON SCHEMA public TO premarketml_user;
\q
EOF
    echo ""
    echo "After setting up the database, update DATABASE_URL in .env"
fi

echo ""
echo "═══════════════════════════════════════════════════════════════"
echo ""
echo -e "${GREEN}Installation complete!${NC}"
echo ""
echo "Next steps:"
echo ""
echo "1. Activate your environment:"
if $USE_CONDA; then
    echo "   conda activate premarketml"
else
    echo "   source venv/bin/activate"
fi
echo ""
echo "2. Edit .env with your API keys:"
echo "   nano .env"
echo ""
echo "3. Start all services:"
echo "   python start_all.py"
echo ""
echo "   Or start individually:"
echo "   - Streamlit:       streamlit run app.py --server.port 5000"
echo "   - Remote Compute:  python remote_compute_server.py"
echo "   - Batch Worker:    python batch_worker.py --poll-interval 30"
echo ""
echo "═══════════════════════════════════════════════════════════════"
