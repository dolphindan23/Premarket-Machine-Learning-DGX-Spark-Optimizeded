"""
Report Publisher Module - Generates and writes report artifacts to disk.

Handles:
- Creating directory structure: reports/{schedule_name}/{run_key}/{TICKER}/
- Generating report.json, report.html, report.pdf per ticker
- Generating run_summary.json at run root
- Updating Postgres with file paths
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

REPORTS_BASE_DIR = "reports"


def get_run_dir(schedule_name: str, run_key: str) -> Path:
    """Get the directory path for a run."""
    return Path(REPORTS_BASE_DIR) / schedule_name / run_key


def get_ticker_dir(schedule_name: str, run_key: str, ticker: str) -> Path:
    """Get the directory path for a ticker within a run."""
    return get_run_dir(schedule_name, run_key) / ticker.upper()


def ensure_dir(path: Path) -> bool:
    """Ensure a directory exists, creating it if necessary."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        return True
    except Exception as e:
        logger.error(f"Failed to create directory {path}: {e}")
        return False


def json_serializer(obj):
    """Custom JSON serializer for non-standard types."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return str(obj)


class ReportPublisher:
    """Handles publishing report artifacts to disk and updating Postgres paths."""
    
    def __init__(self, schedule_name: str, run_key: str, run_id: str):
        self.schedule_name = schedule_name
        self.run_key = run_key
        self.run_id = run_id
        self.run_dir = get_run_dir(schedule_name, run_key)
        self.artifacts_written = []
    
    def publish_ticker_artifact(
        self,
        ticker: str,
        task_type: str,
        result_data: Dict[str, Any],
        direction: str = None,
        confidence: float = None,
        summary: str = None
    ) -> Dict[str, str]:
        """
        Publish a single ticker artifact (report.json, report.html, report.pdf).
        
        Returns dict with paths: {json_path, html_path, pdf_path}
        """
        ticker_dir = get_ticker_dir(self.schedule_name, self.run_key, ticker)
        
        if not ensure_dir(ticker_dir):
            logger.error(f"Failed to create ticker directory: {ticker_dir}")
            return {}
        
        paths = {}
        
        normalized_report = {
            'schema_version': 1,
            'run_id': self.run_id,
            'schedule_name': self.schedule_name,
            'run_key': self.run_key,
            'ticker': ticker.upper(),
            'task_type': task_type,
            'direction': direction,
            'confidence': confidence,
            'summary': summary,
            'generated_at': datetime.utcnow().isoformat() + 'Z',
            'data': result_data
        }
        
        json_path = ticker_dir / "report.json"
        try:
            with open(json_path, 'w') as f:
                json.dump(normalized_report, f, indent=2, default=json_serializer)
            paths['json_path'] = str(json_path)
            logger.info(f"Wrote {json_path}")
        except Exception as e:
            logger.error(f"Failed to write JSON for {ticker}: {e}")
        
        html_content = self._generate_html(normalized_report)
        if html_content:
            html_path = ticker_dir / "report.html"
            try:
                with open(html_path, 'w') as f:
                    f.write(html_content)
                paths['html_path'] = str(html_path)
                logger.info(f"Wrote {html_path}")
            except Exception as e:
                logger.error(f"Failed to write HTML for {ticker}: {e}")
        
        pdf_bytes = self._generate_pdf(html_content) if html_content else None
        if pdf_bytes:
            pdf_path = ticker_dir / "report.pdf"
            try:
                with open(pdf_path, 'wb') as f:
                    f.write(pdf_bytes)
                paths['pdf_path'] = str(pdf_path)
                logger.info(f"Wrote {pdf_path}")
            except Exception as e:
                logger.error(f"Failed to write PDF for {ticker}: {e}")
        
        self.artifacts_written.append({
            'ticker': ticker,
            'task_type': task_type,
            'paths': paths
        })
        
        return paths
    
    def _generate_html(self, report_data: Dict[str, Any]) -> Optional[str]:
        """Generate HTML content from report data."""
        ticker = report_data.get('ticker', 'STOCK')
        direction = report_data.get('direction', 'neutral')
        confidence = report_data.get('confidence')
        summary = report_data.get('summary', '')
        task_type = report_data.get('task_type', '')
        generated_at = report_data.get('generated_at', '')
        data = report_data.get('data', {})
        
        direction_colors = {
            'up': '#22c55e',
            'down': '#ef4444',
            'neutral': '#6b7280'
        }
        direction_color = direction_colors.get(direction, '#6b7280')
        
        data_html = self._format_data_section(data)
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{ticker} - {task_type.replace('_', ' ').title()} Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            background: #f8fafc;
            color: #1e293b;
            padding: 2rem;
        }}
        .container {{ max-width: 800px; margin: 0 auto; }}
        .header {{
            background: linear-gradient(135deg, #1e3a5f 0%, #0f172a 100%);
            color: white;
            padding: 2rem;
            border-radius: 12px;
            margin-bottom: 1.5rem;
        }}
        .header h1 {{ font-size: 2rem; margin-bottom: 0.5rem; }}
        .header .meta {{ opacity: 0.8; font-size: 0.9rem; }}
        .card {{
            background: white;
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .card h2 {{
            font-size: 1.1rem;
            color: #64748b;
            margin-bottom: 1rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        .direction {{
            display: inline-block;
            padding: 0.5rem 1.5rem;
            border-radius: 50px;
            font-weight: bold;
            font-size: 1.2rem;
            color: white;
            background: {direction_color};
            text-transform: uppercase;
        }}
        .confidence {{ color: #64748b; margin-top: 0.5rem; }}
        .summary {{ font-size: 1.1rem; line-height: 1.8; }}
        .data-section {{ margin-top: 1rem; }}
        .data-row {{
            display: flex;
            justify-content: space-between;
            padding: 0.75rem 0;
            border-bottom: 1px solid #e2e8f0;
        }}
        .data-row:last-child {{ border-bottom: none; }}
        .data-label {{ color: #64748b; }}
        .data-value {{ font-weight: 600; }}
        .footer {{
            text-align: center;
            color: #94a3b8;
            font-size: 0.85rem;
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid #e2e8f0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{ticker}</h1>
            <div class="meta">
                {task_type.replace('_', ' ').title()} | {self.schedule_name} | {self.run_key}
            </div>
        </div>
        
        <div class="card">
            <h2>Signal</h2>
            <div class="direction">{direction}</div>
            {f'<div class="confidence">Confidence: {confidence:.1%}</div>' if confidence else ''}
        </div>
        
        {f'<div class="card"><h2>Summary</h2><p class="summary">{summary}</p></div>' if summary else ''}
        
        <div class="card">
            <h2>Analysis Details</h2>
            <div class="data-section">
                {data_html}
            </div>
        </div>
        
        <div class="footer">
            Generated by PreMarketML | {generated_at}
        </div>
    </div>
</body>
</html>"""
        return html
    
    def _format_data_section(self, data: Dict[str, Any], max_depth: int = 2) -> str:
        """Format data dictionary as HTML rows."""
        rows = []
        for key, value in data.items():
            if isinstance(value, dict) and max_depth > 0:
                continue
            elif isinstance(value, (list, dict)):
                display_value = f"{len(value)} items" if isinstance(value, list) else "..."
            elif isinstance(value, float):
                display_value = f"{value:.4f}" if abs(value) < 1 else f"{value:.2f}"
            else:
                display_value = str(value)[:100]
            
            label = key.replace('_', ' ').title()
            rows.append(f'<div class="data-row"><span class="data-label">{label}</span><span class="data-value">{display_value}</span></div>')
        
        return '\n'.join(rows) if rows else '<p>No additional data available.</p>'
    
    def _generate_pdf(self, html_content: str) -> Optional[bytes]:
        """Generate PDF from HTML using WeasyPrint."""
        if not html_content:
            return None
        
        try:
            from weasyprint import HTML
            from io import BytesIO
            pdf_buffer = BytesIO()
            HTML(string=html_content).write_pdf(pdf_buffer)
            return pdf_buffer.getvalue()
        except ImportError:
            logger.warning("WeasyPrint not available, skipping PDF generation")
            return None
        except Exception as e:
            logger.error(f"PDF generation failed: {e}")
            return None
    
    def generate_run_summary(
        self,
        tickers: List[str],
        highlights: Dict[str, Any] = None,
        as_of: datetime = None
    ) -> Optional[str]:
        """
        Generate run_summary.json at the run root.
        
        Returns the path to the summary file.
        """
        if not ensure_dir(self.run_dir):
            return None
        
        summary = {
            'run_id': self.run_id,
            'schedule_name': self.schedule_name,
            'run_key': self.run_key,
            'as_of': (as_of or datetime.utcnow()).isoformat() + 'Z',
            'tickers': tickers,
            'highlights': highlights or {},
            'artifact_count': len(self.artifacts_written),
            'generated_at': datetime.utcnow().isoformat() + 'Z'
        }
        
        summary_path = self.run_dir / "run_summary.json"
        try:
            with open(summary_path, 'w') as f:
                json.dump(summary, f, indent=2, default=json_serializer)
            logger.info(f"Wrote run summary: {summary_path}")
            return str(summary_path)
        except Exception as e:
            logger.error(f"Failed to write run summary: {e}")
            return None
    
    def get_bundle_path(self) -> str:
        """Get the bundle path (run directory) for storing in Postgres."""
        return str(self.run_dir)


def update_artifact_paths(artifact_id: str, paths: Dict[str, str]) -> bool:
    """Update the file paths for an artifact in Postgres."""
    try:
        from api.db import get_db_connection
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_artifacts 
                    SET html_path = %s, pdf_path = %s, md_path = %s
                    WHERE id = %s
                """, (
                    paths.get('html_path'),
                    paths.get('pdf_path'),
                    paths.get('json_path'),
                    artifact_id
                ))
                conn.commit()
                return cur.rowcount > 0
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"Failed to update artifact paths: {e}")
        return False


def update_run_bundle_path(run_id: str, bundle_path: str) -> bool:
    """Update the bundle path for a run in Postgres."""
    try:
        from api.db import get_db_connection
        
        conn = get_db_connection()
        if not conn:
            return False
        
        try:
            with conn.cursor() as cur:
                cur.execute("""
                    UPDATE report_runs 
                    SET bundle_path = %s
                    WHERE id = %s
                """, (bundle_path, run_id))
                conn.commit()
                return cur.rowcount > 0
        finally:
            conn.close()
    except Exception as e:
        logger.error(f"Failed to update run bundle path: {e}")
        return False


def publish_completed_run(run_id: str) -> Optional[str]:
    """
    Publish all artifacts for a completed run.
    
    Fetches all completed artifacts, generates files, updates paths in Postgres.
    Returns the bundle path if successful.
    """
    try:
        from api.db import get_db_connection, RealDictCursor
        
        conn = get_db_connection()
        if not conn:
            return None
        
        try:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT rr.schedule_name, rr.run_key, rr.tickers, rr.as_of
                    FROM report_runs rr WHERE rr.id = %s
                """, (run_id,))
                run = cur.fetchone()
                
                if not run:
                    logger.error(f"Run not found: {run_id}")
                    return None
                
                cur.execute("""
                    SELECT id, ticker, task_type, direction, confidence, summary, result_json
                    FROM report_artifacts
                    WHERE run_id = %s AND status = 'completed'
                """, (run_id,))
                artifacts = cur.fetchall()
            
            schedule_name = run['schedule_name']
            run_key = run['run_key']
            tickers = run['tickers'] if isinstance(run['tickers'], list) else []
            as_of = run['as_of']
            
            publisher = ReportPublisher(schedule_name, run_key, run_id)
            
            highlights = {'up': 0, 'down': 0, 'neutral': 0, 'top_signals': []}
            
            for artifact in artifacts:
                result_data = artifact['result_json'] or {}
                if isinstance(result_data, str):
                    try:
                        result_data = json.loads(result_data)
                    except:
                        result_data = {}
                
                paths = publisher.publish_ticker_artifact(
                    ticker=artifact['ticker'],
                    task_type=artifact['task_type'],
                    result_data=result_data,
                    direction=artifact['direction'],
                    confidence=artifact['confidence'],
                    summary=artifact['summary']
                )
                
                if paths:
                    update_artifact_paths(str(artifact['id']), paths)
                
                direction = artifact['direction']
                if direction in highlights:
                    highlights[direction] += 1
                
                if artifact['confidence'] and artifact['confidence'] > 0.7:
                    highlights['top_signals'].append({
                        'ticker': artifact['ticker'],
                        'direction': direction,
                        'confidence': artifact['confidence']
                    })
            
            highlights['top_signals'] = sorted(
                highlights['top_signals'], 
                key=lambda x: x.get('confidence', 0), 
                reverse=True
            )[:5]
            
            publisher.generate_run_summary(tickers, highlights, as_of)
            
            bundle_path = publisher.get_bundle_path()
            update_run_bundle_path(run_id, bundle_path)
            
            logger.info(f"Published run {run_id} to {bundle_path}")
            return bundle_path
            
        finally:
            conn.close()
            
    except Exception as e:
        logger.error(f"Failed to publish run {run_id}: {e}")
        return None
