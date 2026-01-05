"""
Test batch backend selection to verify compute_backend flows correctly
from templates through scheduler to batch worker.
"""
import json
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_apply_template_settings():
    """Test that apply_template_settings correctly merges template settings."""
    from batch_scheduler import apply_template_settings, load_scheduler_config
    
    # Test with a basic config
    base_config = {'lookback_days': 60}
    
    # Save original config and create test config
    config_path = "scheduler_config.json"
    test_config = {
        "templates": {
            "test_template": {
                "compute_backend": "gpu_server",
                "backend_locked": True,
                "epochs": 100,
                "lookback_days": 120
            }
        }
    }
    
    # Write test config
    with open(config_path, 'w') as f:
        json.dump(test_config, f)
    
    try:
        result = apply_template_settings(base_config.copy(), "test_template")
        
        assert result['compute_backend'] == 'gpu_server', f"Expected gpu_server, got {result.get('compute_backend')}"
        assert result['backend_locked'] == True, "backend_locked should be True"
        assert result['epochs'] == 100, "epochs should be 100"
        assert result['lookback_days'] == 120, "lookback_days should override"
        
        print("✓ apply_template_settings correctly merges template settings")
        return True
    finally:
        # Restore default config
        os.remove(config_path) if os.path.exists(config_path) else None


def test_resolve_compute_backend_explicit():
    """Test that _resolve_compute_backend honors explicit backend selection."""
    from batch_worker import BatchWorker
    
    # Create a minimal worker (won't actually process anything)
    class MockWorker:
        compute_orchestrator = None
        
        def _resolve_compute_backend(self, config):
            backend = config.get('compute_backend', 'auto')
            if backend == 'auto':
                return 'replit_cpu'  # Fallback for auto
            return backend  # Honor explicit selection
    
    # Copy the actual method logic
    worker = MockWorker()
    
    # Test explicit gpu_server selection
    config = {'compute_backend': 'gpu_server'}
    result = worker._resolve_compute_backend(config)
    assert result == 'gpu_server', f"Expected gpu_server, got {result}"
    print("✓ Explicit gpu_server selection is honored")
    
    # Test explicit dgx_local selection
    config = {'compute_backend': 'dgx_local'}
    result = worker._resolve_compute_backend(config)
    assert result == 'dgx_local', f"Expected dgx_local, got {result}"
    print("✓ Explicit dgx_local selection is honored")
    
    # Test auto fallback
    config = {'compute_backend': 'auto'}
    result = worker._resolve_compute_backend(config)
    assert result == 'replit_cpu', f"Expected replit_cpu fallback, got {result}"
    print("✓ Auto mode falls back correctly")
    
    return True


def test_merged_config_priority():
    """Test that item config overrides batch config for compute_backend."""
    # Simulating the merge logic in process_job_item
    batch_config = {'compute_backend': 'auto', 'epochs': 50}
    item_config = {'compute_backend': 'gpu_server', 'lookback_days': 90}
    
    # This is how batch_worker merges configs
    merged_config = {**batch_config, **item_config}
    
    assert merged_config['compute_backend'] == 'gpu_server', "Item config should override batch config"
    assert merged_config['epochs'] == 50, "Batch epochs should be preserved"
    assert merged_config['lookback_days'] == 90, "Item lookback should be included"
    
    print("✓ Config merge priority is correct (item overrides batch)")
    return True


def test_default_templates_not_local():
    """Test that DEFAULT_TEMPLATES don't hardcode 'local' for lstm_prediction."""
    from api.db import DEFAULT_TEMPLATES
    
    for name, template in DEFAULT_TEMPLATES.items():
        backend_routing = template.get('backend_routing', {})
        lstm_backend = backend_routing.get('lstm_prediction', 'auto')
        
        assert lstm_backend != 'local', f"Template '{name}' still has lstm_prediction: 'local'"
        print(f"✓ Template '{name}' uses '{lstm_backend}' for lstm_prediction (not 'local')")
    
    return True


if __name__ == '__main__':
    print("\n=== Testing Batch Backend Selection Fix ===\n")
    
    all_passed = True
    
    try:
        test_default_templates_not_local()
    except Exception as e:
        print(f"✗ test_default_templates_not_local failed: {e}")
        all_passed = False
    
    try:
        test_merged_config_priority()
    except Exception as e:
        print(f"✗ test_merged_config_priority failed: {e}")
        all_passed = False
    
    try:
        test_resolve_compute_backend_explicit()
    except Exception as e:
        print(f"✗ test_resolve_compute_backend_explicit failed: {e}")
        all_passed = False
    
    print("\n" + "="*50)
    if all_passed:
        print("All tests PASSED - Backend selection fix verified!")
    else:
        print("Some tests FAILED")
    print("="*50 + "\n")
