#!/usr/bin/env python3
"""
Queue Status Script - Print queued/scheduled job counts grouped by backend.
Includes NULL backend count for diagnosing legacy job issues.

Usage:
    python scripts/queue_status.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.batch_jobs_db import get_connection


def main():
    print("=" * 50)
    print("BATCH JOB QUEUE STATUS")
    print("=" * 50)
    
    with get_connection() as conn:
        cursor = conn.cursor()
        
        # Queued jobs by backend
        print("\n[QUEUED JOBS BY BACKEND]")
        cursor.execute("""
            SELECT 
                COALESCE(backend, 'NULL') as backend,
                COUNT(*) as count
            FROM batch_job_items
            WHERE status = 'queued'
            GROUP BY backend
            ORDER BY backend
        """)
        rows = cursor.fetchall()
        
        total_queued = 0
        null_count = 0
        for row in rows:
            backend = row[0]
            count = row[1]
            total_queued += count
            if backend == 'NULL':
                null_count = count
            print(f"  {backend:15} : {count}")
        
        if not rows:
            print("  (no queued jobs)")
        
        print(f"\n  Total queued: {total_queued}")
        if null_count > 0:
            print(f"  WARNING: {null_count} jobs have NULL backend (will not be claimed by strict workers)")
        
        # Running jobs by backend
        print("\n[RUNNING JOBS BY BACKEND]")
        cursor.execute("""
            SELECT 
                COALESCE(backend, 'NULL') as backend,
                COUNT(*) as count
            FROM batch_job_items
            WHERE status = 'running'
            GROUP BY backend
            ORDER BY backend
        """)
        rows = cursor.fetchall()
        
        for row in rows:
            print(f"  {row[0]:15} : {row[1]}")
        
        if not rows:
            print("  (no running jobs)")
        
        # Scheduled batches
        print("\n[SCHEDULED BATCHES]")
        cursor.execute("""
            SELECT 
                id, name, scheduled_at, status
            FROM batch_jobs
            WHERE status = 'scheduled'
            ORDER BY scheduled_at
            LIMIT 10
        """)
        rows = cursor.fetchall()
        
        for row in rows:
            print(f"  {row[0]}: {row[1]} @ {row[2]}")
        
        if not rows:
            print("  (no scheduled batches)")
        
        # Failed jobs (last 10)
        print("\n[RECENT FAILED JOBS (last 10)]")
        cursor.execute("""
            SELECT 
                id, symbol, task_type, COALESCE(backend, 'NULL') as backend,
                SUBSTR(error_message, 1, 50) as error_preview
            FROM batch_job_items
            WHERE status = 'failed'
            ORDER BY completed_at DESC
            LIMIT 10
        """)
        rows = cursor.fetchall()
        
        for row in rows:
            print(f"  {row[0]}: {row[1]} ({row[2]}) [{row[3]}] - {row[4]}...")
        
        if not rows:
            print("  (no recent failures)")
    
    print("\n" + "=" * 50)


if __name__ == '__main__':
    main()
