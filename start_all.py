#!/usr/bin/env python3
"""
PreMarketML Unified Startup Script
==================================
Starts all three main services:
- Streamlit App (port 5000)
- Remote Compute Server (port 8001)
- Batch Worker (background processor)

Usage:
    python start_all.py                    # Start all services
    python start_all.py --no-compute       # Skip remote compute server
    python start_all.py --no-batch         # Skip batch worker
"""

import os
import sys
import signal
import subprocess
import time
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DGX_ONLY_VALUES = ("1", "true", "yes", "on")
DGX_ONLY = os.environ.get("PREMARKETML_DGX_ONLY", "0").strip().lower() in DGX_ONLY_VALUES

STREAMLIT_PORT = int(os.environ.get('STREAMLIT_PORT', 5000))
COMPUTE_PORT = int(os.environ.get('COMPUTE_PORT', 8001))
BATCH_POLL_INTERVAL = int(os.environ.get('BATCH_POLL_INTERVAL', 30))

processes = []


def log(service: str, message: str):
    """Print a formatted log message."""
    colors = {
        'streamlit': '\033[94m',     # Blue
        'compute': '\033[92m',       # Green  
        'batch': '\033[93m',         # Yellow
        'main': '\033[95m',          # Magenta
        'error': '\033[91m',         # Red
    }
    reset = '\033[0m'
    color = colors.get(service.lower(), '')
    print(f"{color}[{service.upper()}]{reset} {message}")


def start_streamlit():
    """Start the Streamlit application."""
    log('streamlit', f'Starting Streamlit app on port {STREAMLIT_PORT}...')
    
    cmd = [
        sys.executable, '-m', 'streamlit', 'run', 'app.py',
        '--server.port', str(STREAMLIT_PORT),
        '--server.address', '0.0.0.0',
        '--server.headless', 'true',
        '--browser.gatherUsageStats', 'false'
    ]
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    processes.append(('streamlit', process))
    return process


def start_compute_server():
    """Start the remote compute server."""
    log('compute', f'Starting Remote Compute Server on port {COMPUTE_PORT}...')
    
    env = os.environ.copy()
    env['PORT'] = str(COMPUTE_PORT)
    
    cmd = [
        sys.executable, '-m', 'uvicorn',
        'remote_compute_server:app',
        '--host', '0.0.0.0',
        '--port', str(COMPUTE_PORT),
        '--log-level', 'info'
    ]
    
    process = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    processes.append(('compute', process))
    return process


def start_batch_worker():
    """Start the batch worker."""
    log('batch', f'Starting Batch Worker (poll interval: {BATCH_POLL_INTERVAL}s)...')
    
    cmd = [
        sys.executable, 'batch_worker.py',
        '--poll-interval', str(BATCH_POLL_INTERVAL)
    ]
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    
    processes.append(('batch', process))
    return process


def stream_output(name: str, process: subprocess.Popen):
    """Stream output from a subprocess."""
    try:
        for line in iter(process.stdout.readline, ''):
            if line:
                log(name, line.strip())
    except Exception:
        pass


def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    log('main', 'Shutting down all services...')
    
    for name, proc in processes:
        if proc.poll() is None:
            log('main', f'Stopping {name}...')
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    
    log('main', 'All services stopped.')
    sys.exit(0)


def main():
    parser = argparse.ArgumentParser(description='Start PreMarketML services')
    parser.add_argument('--no-compute', action='store_true', 
                       help='Skip starting the remote compute server')
    parser.add_argument('--no-batch', action='store_true',
                       help='Skip starting the batch worker')
    parser.add_argument('--streamlit-only', action='store_true',
                       help='Only start the Streamlit app')
    
    args = parser.parse_args()
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    if DGX_ONLY:
        print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║        PreMarketML - DGX Spark Only Mode                       ║
    ╠════════════════════════════════════════════════════════════════╣
    ║  Starting services (local only):                               ║
    ║    • Streamlit App         → http://localhost:5000             ║
    ║    • Batch Worker          → Background processor              ║
    ║                                                                 ║
    ║  Remote compute server disabled in DGX-only mode               ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    else:
        print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║              PreMarketML - Unified Startup                     ║
    ╠════════════════════════════════════════════════════════════════╣
    ║  Starting services:                                            ║
    ║    • Streamlit App         → http://localhost:5000             ║
    ║    • Remote Compute Server → http://localhost:8001             ║
    ║    • Batch Worker          → Background processor              ║
    ╚════════════════════════════════════════════════════════════════╝
    """)
    
    if not Path('app.py').exists():
        log('error', 'app.py not found. Run this script from the project root.')
        sys.exit(1)
    
    streamlit_proc = start_streamlit()
    time.sleep(2)
    
    if not args.streamlit_only and not args.no_compute and not DGX_ONLY:
        if Path('remote_compute_server.py').exists():
            compute_proc = start_compute_server()
            time.sleep(1)
        else:
            log('main', 'remote_compute_server.py not found, skipping...')
    elif DGX_ONLY:
        log('main', 'DGX-only mode: skipping remote compute server')
    
    if not args.streamlit_only and not args.no_batch:
        if Path('batch_worker.py').exists():
            batch_proc = start_batch_worker()
        else:
            log('main', 'batch_worker.py not found, skipping...')
    
    log('main', 'All services started. Press Ctrl+C to stop.')
    log('main', f'Open http://localhost:{STREAMLIT_PORT} in your browser')
    print('')
    
    import threading
    
    for name, proc in processes:
        thread = threading.Thread(target=stream_output, args=(name, proc), daemon=True)
        thread.start()
    
    try:
        while True:
            for name, proc in processes:
                if proc.poll() is not None:
                    log('error', f'{name} exited with code {proc.returncode}')
            time.sleep(1)
    except KeyboardInterrupt:
        signal_handler(None, None)


if __name__ == '__main__':
    main()
