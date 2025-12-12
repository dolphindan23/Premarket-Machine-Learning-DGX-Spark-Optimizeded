#!/usr/bin/env python3
"""
PreMarketML Release Builder
Creates a clean distributable zip package for native hosting.
"""

import os
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

VERSION = "1.0.0"
RELEASE_NAME = f"PreMarketML-v{VERSION}"

INCLUDE_FILES = [
    "app.py",
    "batch_worker.py",
    "remote_compute_server.py",
]

INCLUDE_DIRS = [
    "utils",
    "options", 
    "tradingagents_integration",
    "attached_assets",
]

RELEASE_FILES = [
    "release/requirements.txt",
    "release/INSTALL.md",
    "release/.env.example",
    "release/run_app.sh",
    "release/run_app.bat",
]

EXCLUDE_PATTERNS = [
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".git",
    ".cache",
    "*.db",
    "*.sqlite",
    "*.h5",
    "*.keras",
    "*.pkl",
    "*.joblib",
    ".env",
    "*.log",
    "node_modules",
    ".pythonlibs",
    "venv",
    ".replit",
    "replit.nix",
    "uv.lock",
    "pyproject.toml",
]

def should_exclude(path: str) -> bool:
    """Check if path should be excluded."""
    path_lower = path.lower()
    for pattern in EXCLUDE_PATTERNS:
        if pattern.startswith("*"):
            if path_lower.endswith(pattern[1:]):
                return True
        elif pattern in path:
            return True
    return False

def copy_directory(src: Path, dst: Path):
    """Copy directory excluding unwanted files."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if should_exclude(str(item)):
            continue
        if item.is_dir():
            copy_directory(item, dst / item.name)
        else:
            shutil.copy2(item, dst / item.name)

def build_release():
    """Build the release package."""
    print(f"Building {RELEASE_NAME}...")
    
    project_root = Path(__file__).parent.parent
    build_dir = project_root / "build" / RELEASE_NAME
    
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    
    for file_name in INCLUDE_FILES:
        src = project_root / file_name
        if src.exists():
            shutil.copy2(src, build_dir / file_name)
            print(f"  + {file_name}")
    
    for dir_name in INCLUDE_DIRS:
        src = project_root / dir_name
        if src.exists():
            copy_directory(src, build_dir / dir_name)
            print(f"  + {dir_name}/")
    
    for rel_file in RELEASE_FILES:
        src = project_root / rel_file
        if src.exists():
            dst_name = Path(rel_file).name
            shutil.copy2(src, build_dir / dst_name)
            print(f"  + {dst_name}")
    
    (build_dir / "models").mkdir(exist_ok=True)
    (build_dir / "saved_models").mkdir(exist_ok=True)
    (build_dir / "data_cache").mkdir(exist_ok=True)
    
    streamlit_config = build_dir / ".streamlit"
    streamlit_config.mkdir(exist_ok=True)
    (streamlit_config / "config.toml").write_text("""[server]
headless = true
port = 5000
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false

[theme]
base = "dark"
""")
    print("  + .streamlit/config.toml")
    
    zip_path = project_root / "build" / f"{RELEASE_NAME}.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for file in build_dir.rglob('*'):
            if file.is_file():
                arcname = str(file.relative_to(build_dir.parent))
                zipf.write(file, arcname)
    
    print(f"\n✅ Release built successfully!")
    print(f"   📦 {zip_path}")
    print(f"   📁 {build_dir}")
    
    zip_size = zip_path.stat().st_size / (1024 * 1024)
    print(f"   📊 Size: {zip_size:.1f} MB")

if __name__ == "__main__":
    build_release()
