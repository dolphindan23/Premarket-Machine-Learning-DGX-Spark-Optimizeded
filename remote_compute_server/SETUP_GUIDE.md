# PreMarketML Remote Compute Server Setup Guide

This guide will help you set up your Ubuntu server with NVIDIA GPU to handle ML workloads for PreMarketML.

## Prerequisites

- Ubuntu 22.04 or later
- NVIDIA GPU with drivers installed
- Docker and Docker Compose
- Cloudflare account (free tier works)

## Step 1: Install NVIDIA Docker Support

```bash
# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Verify GPU access in Docker
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi
```

## Step 2: Clone and Configure

```bash
# Create directory for the server
mkdir -p ~/premarketml-compute
cd ~/premarketml-compute

# Copy the server files (from remote_compute_server/ in this repo)
# Or clone the repo and navigate to remote_compute_server/

# Create environment file
cat > .env << EOF
PREMARKETML_API_TOKEN=your-secure-token-here-$(openssl rand -hex 16)
EOF

# Note the token - you'll need it for Replit
cat .env
```

## Step 3: Start the Services

```bash
# Build and start
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f

# Pull a default Ollama model (wait for containers to be ready first)
docker exec ollama ollama pull qwen3:8b
```

## Step 4: Set Up Cloudflare Tunnel

### Install cloudflared

```bash
# Download and install
curl -L https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o cloudflared
chmod +x cloudflared
sudo mv cloudflared /usr/local/bin/

# Login to Cloudflare (opens browser)
cloudflared tunnel login
```

### Create the Tunnel

```bash
# Create a tunnel (remember the tunnel ID)
cloudflared tunnel create premarketml

# Create config file
mkdir -p ~/.cloudflared
cat > ~/.cloudflared/config.yml << EOF
tunnel: premarketml
credentials-file: /home/$USER/.cloudflared/<TUNNEL-ID>.json

ingress:
  - hostname: compute.yourdomain.com
    service: http://localhost:8080
  - service: http_status:404
EOF

# Route DNS (replace with your domain)
cloudflared tunnel route dns premarketml compute.yourdomain.com
```

### Run as a Service

```bash
# Install as systemd service
sudo cloudflared service install

# Start the service
sudo systemctl start cloudflared
sudo systemctl enable cloudflared

# Check status
sudo systemctl status cloudflared
```

## Step 5: Configure Replit

In your Replit project, add these **Secrets**:

1. `REMOTE_COMPUTE_URL` = `https://compute.yourdomain.com`
2. `REMOTE_COMPUTE_TOKEN` = `your-secure-token-from-step-2`

The app will automatically detect and use your remote server!

## Verification

### Test the connection locally:

```bash
curl http://localhost:8080/health
```

Expected output:
```json
{
  "status": "healthy",
  "gpu_available": true,
  "gpu_name": "NVIDIA GeForce RTX ...",
  "cuda_version": "12.1",
  "timestamp": "..."
}
```

### Test through Cloudflare:

```bash
curl -H "X-API-Token: your-token" https://compute.yourdomain.com/health
```

## Pulling More Ollama Models

```bash
# Popular models for market analysis
docker exec ollama ollama pull qwen3:8b
docker exec ollama ollama pull phi4-mini-reasoning:3.8b
docker exec ollama ollama pull mistral:7b
docker exec ollama ollama pull llama3.2:latest

# Check installed models
docker exec ollama ollama list
```

## Troubleshooting

### GPU not detected

```bash
# Check NVIDIA driver
nvidia-smi

# Check Docker GPU access
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi

# Restart Docker
sudo systemctl restart docker
```

### Tunnel not connecting

```bash
# Check tunnel status
cloudflared tunnel info premarketml

# View tunnel logs
sudo journalctl -u cloudflared -f
```

### Server errors

```bash
# View container logs
docker-compose logs premarketml-compute

# Restart services
docker-compose restart
```

## Resource Usage

Expected resource usage on your i7-14700K with NVIDIA GPU:

| Task | CPU | GPU | RAM | Time |
|------|-----|-----|-----|------|
| LSTM Training (50 epochs) | 10-20% | 30-50% | 2-4 GB | 1-5 min |
| Stock Prediction | 5% | 20% | 1 GB | <10 sec |
| Pattern Detection | 10% | 40% | 2 GB | <30 sec |
| Ollama Chat | 20-40% | 60-80% | 4-8 GB | 5-30 sec |

## Security Notes

1. **API Token**: Keep your token secret. It's required for all requests.
2. **Cloudflare Tunnel**: Encrypts traffic end-to-end. No exposed ports.
3. **Firewall**: Your server doesn't need any open ports for this to work.
4. **Updates**: Regularly update Docker images for security patches.

## Quick Commands Reference

```bash
# Start services
docker-compose up -d

# Stop services
docker-compose down

# View logs
docker-compose logs -f

# Restart after config change
docker-compose restart

# Update containers
docker-compose pull
docker-compose up -d

# Check tunnel status
cloudflared tunnel info premarketml
```

---

**Your remote compute server is now ready!** 

The PreMarketML app on Replit will automatically use your server for heavy ML tasks, keeping your Replit resource usage low.
