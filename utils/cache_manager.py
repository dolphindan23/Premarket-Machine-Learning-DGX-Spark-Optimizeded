"""
Cache management utility to prevent cache buildup.
Automatically monitors and clears cache directories when they exceed thresholds.
"""

import os
import shutil
import time
from pathlib import Path
from typing import Tuple, List

MAX_CACHE_SIZE_MB = 500
CACHE_DIRECTORIES = [
    Path.home() / ".cache" / "streamlit",
    Path.home() / ".cache" / "pip",
    Path.home() / ".cache" / "huggingface",
    Path("/tmp"),
]

MAX_FILE_AGE_DAYS = 7


def get_directory_size(path: Path) -> int:
    """Get total size of a directory in bytes."""
    total_size = 0
    try:
        if path.exists() and path.is_dir():
            for dirpath, dirnames, filenames in os.walk(path):
                for filename in filenames:
                    filepath = Path(dirpath) / filename
                    try:
                        if filepath.exists() and not filepath.is_symlink():
                            total_size += filepath.stat().st_size
                    except (OSError, PermissionError):
                        continue
    except (OSError, PermissionError):
        pass
    return total_size


def bytes_to_mb(bytes_size: int) -> float:
    """Convert bytes to megabytes."""
    return bytes_size / (1024 * 1024)


def get_cache_status() -> Tuple[float, List[dict]]:
    """
    Get current cache status.
    Returns total size in MB and list of directory info.
    """
    total_size = 0
    directory_info = []
    
    for cache_dir in CACHE_DIRECTORIES:
        if cache_dir.exists():
            size = get_directory_size(cache_dir)
            total_size += size
            directory_info.append({
                'path': str(cache_dir),
                'size_mb': round(bytes_to_mb(size), 2),
                'exists': True
            })
        else:
            directory_info.append({
                'path': str(cache_dir),
                'size_mb': 0,
                'exists': False
            })
    
    return round(bytes_to_mb(total_size), 2), directory_info


def clear_old_files(directory: Path, max_age_days: int = MAX_FILE_AGE_DAYS) -> int:
    """
    Remove files older than max_age_days from a directory.
    Returns number of files removed.
    """
    files_removed = 0
    cutoff_time = time.time() - (max_age_days * 24 * 60 * 60)
    
    try:
        if not directory.exists():
            return 0
            
        for item in directory.rglob('*'):
            try:
                if item.is_file() and not item.is_symlink():
                    if item.stat().st_mtime < cutoff_time:
                        item.unlink()
                        files_removed += 1
            except (OSError, PermissionError):
                continue
    except (OSError, PermissionError):
        pass
    
    return files_removed


def clear_streamlit_cache() -> bool:
    """Clear Streamlit's cache directory."""
    cache_path = Path.home() / ".cache" / "streamlit"
    try:
        if cache_path.exists():
            shutil.rmtree(cache_path, ignore_errors=True)
            return True
    except Exception:
        pass
    return False


def clear_pip_cache() -> bool:
    """Clear pip's cache directory."""
    cache_path = Path.home() / ".cache" / "pip"
    try:
        if cache_path.exists():
            shutil.rmtree(cache_path, ignore_errors=True)
            return True
    except Exception:
        pass
    return False


def clear_tmp_old_files() -> int:
    """Clear old files from /tmp directory."""
    return clear_old_files(Path("/tmp"), max_age_days=1)


def cleanup_cache(force: bool = False) -> dict:
    """
    Main cleanup function.
    If force=True, clears all caches regardless of size.
    Otherwise, only clears if total cache exceeds MAX_CACHE_SIZE_MB.
    
    Returns dict with cleanup results.
    """
    total_size_mb, dir_info = get_cache_status()
    
    result = {
        'size_before_mb': total_size_mb,
        'threshold_mb': MAX_CACHE_SIZE_MB,
        'cleanup_performed': False,
        'actions': []
    }
    
    if not force and total_size_mb < MAX_CACHE_SIZE_MB:
        result['message'] = f"Cache size ({total_size_mb}MB) is below threshold ({MAX_CACHE_SIZE_MB}MB)"
        return result
    
    result['cleanup_performed'] = True
    
    tmp_files = clear_tmp_old_files()
    result['actions'].append(f"Cleared {tmp_files} old files from /tmp")
    
    if total_size_mb > MAX_CACHE_SIZE_MB * 0.8:
        if clear_streamlit_cache():
            result['actions'].append("Cleared Streamlit cache")
        
        if clear_pip_cache():
            result['actions'].append("Cleared pip cache")
    
    new_size_mb, _ = get_cache_status()
    result['size_after_mb'] = new_size_mb
    result['freed_mb'] = round(total_size_mb - new_size_mb, 2)
    result['message'] = f"Freed {result['freed_mb']}MB of cache space"
    
    return result


def startup_cache_check() -> dict:
    """
    Run cache check at app startup.
    - Always clears old /tmp files (>1 day)
    - Clears Streamlit/pip caches when at 80% of threshold
    - Full cleanup when over threshold
    Returns status dict.
    """
    total_size_mb, _ = get_cache_status()
    actions = []
    cleanup_performed = False
    
    tmp_files = clear_tmp_old_files()
    if tmp_files > 0:
        actions.append(f"Cleared {tmp_files} old files from /tmp")
        cleanup_performed = True
    
    warning_threshold = MAX_CACHE_SIZE_MB * 0.8
    
    if total_size_mb >= warning_threshold:
        cleanup_performed = True
        
        if clear_streamlit_cache():
            actions.append("Cleared Streamlit cache")
        
        if clear_pip_cache():
            actions.append("Cleared pip cache")
    
    current_size_mb, _ = get_cache_status()
    
    if current_size_mb >= MAX_CACHE_SIZE_MB:
        hf_cache = Path.home() / ".cache" / "huggingface"
        if hf_cache.exists():
            try:
                shutil.rmtree(hf_cache, ignore_errors=True)
                actions.append("Cleared HuggingFace cache")
                cleanup_performed = True
            except Exception:
                pass
    
    new_size_mb, _ = get_cache_status()
    freed_mb = round(total_size_mb - new_size_mb, 2)
    
    still_over_threshold = new_size_mb >= MAX_CACHE_SIZE_MB
    
    return {
        'startup_check': True,
        'cleanup_performed': cleanup_performed,
        'size_before_mb': total_size_mb,
        'size_after_mb': new_size_mb,
        'freed_mb': freed_mb,
        'threshold_mb': MAX_CACHE_SIZE_MB,
        'still_over_threshold': still_over_threshold,
        'actions': actions,
        'message': f"Freed {freed_mb}MB" if cleanup_performed else 'Cache size within limits',
        'warning': 'Cache still exceeds threshold after cleanup' if still_over_threshold else None
    }
