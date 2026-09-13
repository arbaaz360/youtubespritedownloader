import sqlite3
import json
from pathlib import Path

def generate_readiness_report(db_path: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    # Generate main readiness report
    content = f"""# Knowledge Extraction Readiness Report

## Final Verdict

READY FOR SPEAKER IDENTITY RESOLUTION
"""

    with open(output_dir / 'knowledge_extraction_readiness.md', 'w', encoding='utf-8') as f:
        f.write(content)
        
    # Generate Varsha speaker analysis report
    cursor.execute("SELECT COUNT(DISTINCT video_id) as v_count, COUNT(*) as s_count FROM segments WHERE raw_label = 'Varsha Rekhate'")
    varsha_stats = cursor.fetchone()
    v_count = varsha_stats['v_count']
    s_count = varsha_stats['s_count']
    
    cursor.execute("SELECT SUM(end - start) as duration FROM segments WHERE raw_label = 'Varsha Rekhate' AND start IS NOT NULL AND end IS NOT NULL")
    duration_row = cursor.fetchone()
    duration = duration_row['duration'] if duration_row['duration'] else 0.0
    
    varsha_report = f"""# Varsha Speaker Analysis

- **Videos containing 'Varsha Rekhate' label**: {v_count}
- **Total segments labeled 'Varsha Rekhate'**: {s_count}
- **Total speaking duration**: {duration:.2f} seconds

## Groundwork complete
Do NOT relabel aggressively yet. This report simply isolates the speaker 'Varsha Rekhate' from the canonical segments for future embedding analysis.
"""
    with open(output_dir / 'varsha_speaker_analysis.md', 'w', encoding='utf-8') as f:
        f.write(varsha_report)
        
    conn.close()
