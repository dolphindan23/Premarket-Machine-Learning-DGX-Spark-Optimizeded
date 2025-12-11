# 🚀 Quick Start Guide

Get your Jetson backend up and running in 5 minutes!

## Prerequisites

✅ NVIDIA Jetson device (any model)  
✅ Python 3.8+ installed  
✅ Internet connection  

## Step 1: Copy Files to Jetson

Transfer all files from `jetson_backend_reference/` to your Jetson:

```bash
# On your Jetson
cd ~
mkdir -p PreMarketMLai
# Copy all files here
```

## Step 2: Install Dependencies

```bash
cd ~/PreMarketMLai

# Create conda environment (recommended)
conda create -n premarketml-api python=3.10
conda activate premarketml-api

# Install requirements
pip install -r requirements.txt
```

## Step 3: Test Locally

```bash
# Start the server
./start_server.sh

# Or manually:
python -m uvicorn api:app --host 0.0.0.0 --port 8008
```

Open browser: `http://localhost:8008`

You should see:
```json
{
  "app": "PreMarketML backend",
  "ml_available": true,
  "vision_available": true,
  "status": "online"
}
```

## Step 4: Setup Cloudflare Tunnel

```bash
# Install cloudflared
wget https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64
sudo mv cloudflared-linux-arm64 /usr/local/bin/cloudflared
sudo chmod +x /usr/local/bin/cloudflared

# Login to Cloudflare
cloudflared tunnel login

# Create tunnel
cloudflared tunnel create premarketml-api

# Get your tunnel ID
cloudflared tunnel list
```

## Step 5: Configure Tunnel

Create `/etc/cloudflared/config.yml`:

```yaml
tunnel: YOUR_TUNNEL_ID  # From step 4
credentials-file: /home/YOUR_USER/.cloudflared/YOUR_TUNNEL_ID.json

ingress:
  - hostname: api.croptech.ai
    service: http://localhost:8008
  - service: http_status:404
```

## Step 6: Route DNS

```bash
cloudflared tunnel route dns premarketml-api api.croptech.ai
```

## Step 7: Start Services

```bash
# Start API server
cd ~/PreMarketMLai
./start_server.sh &

# Start Cloudflare tunnel
sudo cloudflared service install
sudo systemctl start cloudflared
sudo systemctl enable cloudflared
```

## Step 8: Update Domain Nameservers

Go to your domain registrar (where you bought croptech.ai) and update nameservers to:
- `dante.ns.cloudflare.com`
- `fiona.ns.cloudflare.com`

**Wait 10 minutes to 48 hours for DNS propagation**

## Step 9: Test Public Access

```bash
curl https://api.croptech.ai/
```

## Step 10: Connect Streamlit App

Your Streamlit app on Replit should automatically connect once DNS is live!

Check the sidebar - you should see:
- 🟢 ML Backend: Online
- 🟢 Vision Backend: Online

---

## 🐛 Troubleshooting

**API not starting?**
```bash
# Check if port 8008 is already in use
sudo lsof -i :8008

# Check Python errors
python api.py
```

**Tunnel not working?**
```bash
# Check tunnel status
sudo systemctl status cloudflared

# View logs
sudo journalctl -u cloudflared -f
```

**DNS not resolving?**
```bash
# Check DNS propagation
nslookup api.croptech.ai 8.8.8.8

# Or use: https://dnschecker.org/#A/api.croptech.ai
```

**GPU not detected?**
```bash
# Check GPU
nvidia-smi

# Test PyTorch GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

---

## 📊 Testing the API

Run the test script:
```bash
python test_api.py
```

---

## 🎉 Done!

Your Jetson backend is now live and connected to the Streamlit app!

Go to your Streamlit app and:
1. Load sample data
2. Train a model using "Jetson Thor (Remote GPU)"
3. Generate predictions
4. Detect chart patterns

Enjoy GPU-accelerated stock market predictions! 🚀
