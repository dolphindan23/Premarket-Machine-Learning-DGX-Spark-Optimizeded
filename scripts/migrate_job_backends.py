#!/usr/bin/env python3
"""
Migration script to backfill existing queued jobs with correct backend values.

This script:
1. Scans all queued/pending batch_job_items
2. Derives the correct backend from model_type in config
3. Updates any mismatched backend values
4. Reports statistics

Run with: python scripts/migrate_job_backends.py [--dry-run]
"""

import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.batch_jobs_db import get_connection, init_database
from utils.model_backend import backend_for_model


def migrate_job_backends(dry_run: bool = False):
    """Migrate job backends based on model_type in config."""
    init_database()
    
    stats = {
        'total_scanned': 0,
        'already_correct': 0,
        'updated': 0,
        'errors': 0,
        'updates': []
    }
    
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # Get all jobs that need backend correction (including running/stuck jobs)
        cursor.execute("""
            SELECT id, batch_id, symbol, task_type, config_json, backend, status
            FROM batch_job_items
            WHERE status IN ('queued', 'pending', 'running')
        """)
        
        items = cursor.fetchall()
        stats['total_scanned'] = len(items)
        
        for item in items:
            try:
                item_id = item['id']
                task_type = item['task_type']
                current_backend = item['backend']  # Can be NULL
                config_json = item['config_json']
                
                # Parse config to get model_type
                config = {}
                if config_json:
                    try:
                        config = json.loads(config_json)
                    except:
                        pass
                
                model_type = config.get('model_type', '')
                
                # Derive correct backend based on model_type or task_type
                if model_type:
                    correct_backend = backend_for_model(model_type)
                else:
                    correct_backend = backend_for_model(task_type)
                
                # Determine if update is needed:
                # - NULL backend always needs update
                # - Mismatched backend needs update
                needs_update = (current_backend is None) or (current_backend != correct_backend)
                old_backend_display = current_backend if current_backend else 'NULL'
                
                if not needs_update:
                    stats['already_correct'] += 1
                else:
                    stats['updates'].append({
                        'id': item_id,
                        'symbol': item['symbol'],
                        'model_type': model_type or task_type,
                        'old_backend': old_backend_display,
                        'new_backend': correct_backend
                    })
                    
                    if not dry_run:
                        # For running jobs, also reset status/lease/worker so they can be reclaimed
                        if item['status'] == 'running':
                            cursor.execute("""
                                UPDATE batch_job_items
                                SET backend = ?,
                                    status = 'queued',
                                    started_at = NULL,
                                    worker_id = NULL,
                                    lease_expires_at = NULL,
                                    last_heartbeat_at = NULL,
                                    last_stage = 'migrated_backend'
                                WHERE id = ?
                            """, (correct_backend, item_id))
                        else:
                            cursor.execute("""
                                UPDATE batch_job_items
                                SET backend = ?
                                WHERE id = ?
                            """, (correct_backend, item_id))
                        stats['updated'] += 1
                    else:
                        stats['updated'] += 1
                        
            except Exception as e:
                stats['errors'] += 1
                print(f"Error processing job {item['id']}: {e}")
        
        if not dry_run:
            conn.commit()
    
    return stats


def main():
    parser = argparse.ArgumentParser(description='Migrate job backends based on model_type')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be changed without making changes')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Job Backend Migration Script")
    print("=" * 60)
    
    if args.dry_run:
        print("DRY RUN MODE - No changes will be made")
    
    print()
    
    stats = migrate_job_backends(dry_run=args.dry_run)
    
    print(f"Total jobs scanned: {stats['total_scanned']}")
    print(f"Already correct:    {stats['already_correct']}")
    print(f"{'Would update:' if args.dry_run else 'Updated:'}       {stats['updated']}")
    print(f"Errors:             {stats['errors']}")
    print()
    
    if stats['updates']:
        print("Updates:")
        for update in stats['updates'][:20]:  # Show first 20
            print(f"  {update['id']} ({update['symbol']}) {update['model_type']}: "
                  f"{update['old_backend']} -> {update['new_backend']}")
        if len(stats['updates']) > 20:
            print(f"  ... and {len(stats['updates']) - 20} more")
    else:
        print("No updates needed - all backends are correct!")
    
    print()
    print("=" * 60)
    
    if args.dry_run and stats['updated'] > 0:
        print("Run without --dry-run to apply these changes")


if __name__ == '__main__':
    main()
