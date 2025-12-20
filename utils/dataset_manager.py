"""
Dataset Manager - Manages custom OHLCV and trending datasets configuration.

Allows users to add/remove Kaggle and HuggingFace datasets via the UI.
Datasets are stored in data_cache/datasets.json.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class DatasetConfig:
    """Configuration for a dataset source."""
    id: str  # Format: "kaggle:username/dataset" or "hf:org/dataset"
    type: str  # "ohlcv" or "trending"
    name: str  # Display name
    enabled: bool = True
    added_at: Optional[str] = None
    file_pattern: Optional[str] = None  # e.g., "*.csv" or specific filename


class DatasetManager:
    """Manages the datasets.json configuration file."""
    
    CONFIG_DIR = Path("data_cache")
    CONFIG_FILE = "datasets.json"
    
    # Default datasets (built-in)
    DEFAULT_DATASETS = [
        DatasetConfig(
            id="kaggle:joebeachcapital/s-and-p500-index-stocks-daily-updated",
            type="ohlcv",
            name="S&P 500 Daily",
            enabled=True,
            file_pattern="*.csv"
        ),
        DatasetConfig(
            id="kaggle:svaningelgem/nasdaq-daily-stock-prices",
            type="ohlcv",
            name="NASDAQ Daily",
            enabled=True,
            file_pattern="*.csv"
        ),
        DatasetConfig(
            id="kaggle:nikhil1e9/netflix-stock-price",
            type="ohlcv",
            name="MAANNG Stocks",
            enabled=True,
            file_pattern="*.csv"
        ),
        DatasetConfig(
            id="kaggle:isaaclopgu/nvidia-stock-data-daily-updated",
            type="ohlcv",
            name="NVIDIA Daily",
            enabled=True,
            file_pattern="*.csv"
        ),
    ]
    
    def __init__(self):
        """Initialize dataset manager."""
        self.CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        self._config_path = self.CONFIG_DIR / self.CONFIG_FILE
        self._ensure_config_exists()
    
    def _ensure_config_exists(self):
        """Create default config if it doesn't exist."""
        if not self._config_path.exists():
            self._save_datasets([asdict(d) for d in self.DEFAULT_DATASETS])
    
    def _load_config(self) -> dict:
        """Load the datasets.json config file."""
        self._ensure_config_exists()
        try:
            with open(self._config_path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {"datasets": [asdict(d) for d in self.DEFAULT_DATASETS], "version": 1}
    
    def _save_config(self, config: dict):
        """Save config to datasets.json with atomic write."""
        config["updated_at"] = datetime.now().isoformat()
        temp_path = self._config_path.with_suffix('.tmp')
        try:
            with open(temp_path, 'w') as f:
                json.dump(config, f, indent=2)
            temp_path.replace(self._config_path)
        except Exception as e:
            if temp_path.exists():
                temp_path.unlink()
            raise e
    
    def _save_datasets(self, datasets: List[dict]):
        """Save datasets list to config."""
        config = {
            "version": 1,
            "datasets": datasets,
            "updated_at": datetime.now().isoformat()
        }
        self._save_config(config)
    
    def load_datasets(self) -> List[DatasetConfig]:
        """Load all datasets from config."""
        config = self._load_config()
        datasets = []
        for d in config.get("datasets", []):
            try:
                datasets.append(DatasetConfig(
                    id=d.get("id", ""),
                    type=d.get("type", "ohlcv"),
                    name=d.get("name", "Unknown"),
                    enabled=d.get("enabled", True),
                    added_at=d.get("added_at"),
                    file_pattern=d.get("file_pattern")
                ))
            except Exception:
                continue
        return datasets
    
    def save_datasets(self, datasets: List[DatasetConfig]):
        """Save datasets to config."""
        self._save_datasets([asdict(d) for d in datasets])
    
    def get_dataset_by_id(self, dataset_id: str) -> Optional[DatasetConfig]:
        """Get a dataset by its ID."""
        for ds in self.load_datasets():
            if ds.id == dataset_id:
                return ds
        return None
    
    def add_dataset(
        self,
        dataset_id: str,
        dataset_type: str = "ohlcv",
        name: str = "",
        enabled: bool = True,
        file_pattern: Optional[str] = None
    ) -> bool:
        """
        Add a new dataset to the config.
        
        Args:
            dataset_id: Format "kaggle:username/dataset" or "hf:org/dataset"
            dataset_type: "ohlcv" or "trending"
            name: Display name (auto-generated if empty)
            enabled: Whether dataset is enabled
            file_pattern: Optional file pattern filter
            
        Returns:
            True if added successfully, False if already exists
        """
        datasets = self.load_datasets()
        
        # Check for duplicates
        if any(d.id == dataset_id for d in datasets):
            return False
        
        # Auto-generate name from ID if not provided
        if not name:
            # Extract dataset name from ID
            parts = dataset_id.split(":")
            if len(parts) == 2:
                slug = parts[1].split("/")[-1]
                name = slug.replace("-", " ").replace("_", " ").title()
            else:
                name = dataset_id
        
        new_dataset = DatasetConfig(
            id=dataset_id,
            type=dataset_type,
            name=name,
            enabled=enabled,
            added_at=datetime.now().isoformat(),
            file_pattern=file_pattern
        )
        
        datasets.append(new_dataset)
        self.save_datasets(datasets)
        return True
    
    def remove_dataset(self, dataset_id: str) -> bool:
        """
        Remove a dataset by ID.
        
        Returns:
            True if removed, False if not found
        """
        datasets = self.load_datasets()
        original_len = len(datasets)
        datasets = [d for d in datasets if d.id != dataset_id]
        
        if len(datasets) < original_len:
            self.save_datasets(datasets)
            return True
        return False
    
    def update_dataset(self, dataset_id: str, **kwargs) -> bool:
        """
        Update a dataset's properties.
        
        Args:
            dataset_id: ID of dataset to update
            **kwargs: Properties to update (name, enabled, type, file_pattern)
            
        Returns:
            True if updated, False if not found
        """
        datasets = self.load_datasets()
        
        for i, ds in enumerate(datasets):
            if ds.id == dataset_id:
                for key, value in kwargs.items():
                    if hasattr(ds, key):
                        setattr(datasets[i], key, value)
                self.save_datasets(datasets)
                return True
        return False
    
    def toggle_dataset(self, dataset_id: str) -> Optional[bool]:
        """
        Toggle a dataset's enabled state.
        
        Returns:
            New enabled state, or None if not found
        """
        datasets = self.load_datasets()
        
        for ds in datasets:
            if ds.id == dataset_id:
                ds.enabled = not ds.enabled
                self.save_datasets(datasets)
                return ds.enabled
        return None
    
    def get_enabled_datasets(self, dataset_type: Optional[str] = None) -> List[DatasetConfig]:
        """
        Get all enabled datasets, optionally filtered by type.
        
        Args:
            dataset_type: Filter by type ("ohlcv" or "trending"), or None for all
            
        Returns:
            List of enabled datasets
        """
        datasets = self.load_datasets()
        result = [d for d in datasets if d.enabled]
        
        if dataset_type:
            result = [d for d in result if d.type == dataset_type]
        
        return result
    
    def get_datasets_by_type(self, dataset_type: str) -> List[DatasetConfig]:
        """Get all datasets of a specific type (enabled or not)."""
        return [d for d in self.load_datasets() if d.type == dataset_type]
    
    def parse_dataset_url(self, url_or_id: str) -> Optional[Dict[str, str]]:
        """
        Parse a dataset URL or ID into components.
        
        Supports:
        - Kaggle URLs: https://www.kaggle.com/datasets/username/dataset-name
        - Kaggle IDs: kaggle:username/dataset-name or username/dataset-name
        - HuggingFace URLs: https://huggingface.co/datasets/org/dataset-name
        - HuggingFace IDs: hf:org/dataset-name
        
        Returns:
            Dict with 'source' (kaggle/hf), 'id' (full ID), 'slug' (username/dataset)
            or None if parsing fails
        """
        url_or_id = url_or_id.strip()
        
        # Already formatted ID
        if url_or_id.startswith("kaggle:"):
            slug = url_or_id[7:]
            return {"source": "kaggle", "id": url_or_id, "slug": slug}
        
        if url_or_id.startswith("hf:"):
            slug = url_or_id[3:]
            return {"source": "hf", "id": url_or_id, "slug": slug}
        
        # Kaggle URL
        if "kaggle.com" in url_or_id:
            # Extract username/dataset from URL
            import re
            match = re.search(r'kaggle\.com/datasets?/([^/]+/[^/?#]+)', url_or_id)
            if match:
                slug = match.group(1)
                return {"source": "kaggle", "id": f"kaggle:{slug}", "slug": slug}
        
        # HuggingFace URL
        if "huggingface.co" in url_or_id:
            import re
            match = re.search(r'huggingface\.co/datasets/([^/]+/[^/?#]+)', url_or_id)
            if match:
                slug = match.group(1)
                return {"source": "hf", "id": f"hf:{slug}", "slug": slug}
        
        # Assume it's a Kaggle slug (username/dataset format)
        if "/" in url_or_id and len(url_or_id.split("/")) == 2:
            return {"source": "kaggle", "id": f"kaggle:{url_or_id}", "slug": url_or_id}
        
        return None
    
    def reset_to_defaults(self):
        """Reset datasets to default configuration."""
        self._save_datasets([asdict(d) for d in self.DEFAULT_DATASETS])


# Convenience functions for quick access
_manager = None

def get_manager() -> DatasetManager:
    """Get singleton DatasetManager instance."""
    global _manager
    if _manager is None:
        _manager = DatasetManager()
    return _manager


def get_enabled_ohlcv_datasets() -> List[DatasetConfig]:
    """Get all enabled OHLCV datasets."""
    return get_manager().get_enabled_datasets("ohlcv")


def get_enabled_trending_datasets() -> List[DatasetConfig]:
    """Get all enabled trending datasets."""
    return get_manager().get_enabled_datasets("trending")


def add_dataset_from_url(url_or_id: str, name: str = "", dataset_type: str = "ohlcv") -> Optional[str]:
    """
    Add a dataset from URL or ID string.
    
    Returns:
        The dataset ID if successful, None if failed
    """
    manager = get_manager()
    parsed = manager.parse_dataset_url(url_or_id)
    
    if not parsed:
        return None
    
    success = manager.add_dataset(
        dataset_id=parsed["id"],
        dataset_type=dataset_type,
        name=name
    )
    
    return parsed["id"] if success else None
