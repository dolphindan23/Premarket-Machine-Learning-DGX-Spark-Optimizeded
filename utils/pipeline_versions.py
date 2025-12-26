"""
Pipeline Versioning Constants
Version tracking for feature pipeline, indicators, scalers, and models.
Used in cache manifests for automatic invalidation on version change.
"""

FEATURE_PIPELINE_VERSION = "2.0.0"

INDICATOR_VERSION = "1.2.0"

SCALER_VERSION = "1.0.0"

MODEL_SCHEMA_VERSION = "1.1.0"

DATA_FORMAT_VERSION = "1.0.0"

def get_all_versions() -> dict:
    return {
        'feature_pipeline': FEATURE_PIPELINE_VERSION,
        'indicator': INDICATOR_VERSION,
        'scaler': SCALER_VERSION,
        'model_schema': MODEL_SCHEMA_VERSION,
        'data_format': DATA_FORMAT_VERSION
    }


def get_cache_version_key() -> str:
    return f"fp{FEATURE_PIPELINE_VERSION}_ind{INDICATOR_VERSION}_sc{SCALER_VERSION}"


def versions_match(manifest_versions: dict) -> bool:
    current = get_all_versions()
    for key in ['feature_pipeline', 'indicator', 'scaler']:
        if manifest_versions.get(key) != current.get(key):
            return False
    return True
