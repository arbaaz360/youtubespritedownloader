import sqlite3
import json
from pathlib import Path
import os
from src.database import CorpusDatabase

def run_audit(base_dir: Path):
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)
    derived_dir = base_dir / "data" / "derived"
    derived_dir.mkdir(exist_ok=True, parents=True)
    
    with db.conn:
        cursor = db.conn.cursor()
        
        # We need video durations to calculate percentage_of_video_speech
        cursor.execute("SELECT video_id, duration FROM videos")
        video_durations = {row['video_id']: row['duration'] for row in cursor.fetchall()}
        
        # Calculate utterance count per speaker instance
        cursor.execute('''
            SELECT speaker_instance_id, COUNT(utterance_id) as utterance_count
            FROM utterances
            GROUP BY speaker_instance_id
        ''')
        utterance_counts = {row['speaker_instance_id']: row['utterance_count'] for row in cursor.fetchall()}
        
        # Main aggregation on segments
        cursor.execute('''
            SELECT 
                speaker_instance_id,
                video_id,
                raw_label,
                COUNT(segment_id) as segment_count,
                SUM(end - start) as total_speech_duration,
                MIN(start) as first_timestamp,
                MAX(end) as last_timestamp
            FROM segments
            GROUP BY speaker_instance_id
            ORDER BY video_id, first_timestamp
        ''')
        
        instances = cursor.fetchall()
        
        results = []
        for inst in instances:
            d = dict(inst)
            vid = d['video_id']
            d['utterance_count'] = utterance_counts.get(d['speaker_instance_id'], 0)
            
            # Additional derived properties
            vid_dur = video_durations.get(vid)
            if vid_dur and vid_dur > 0 and d['total_speech_duration'] is not None:
                d['percentage_of_video_speech'] = round((d['total_speech_duration'] / vid_dur) * 100, 2)
            else:
                d['percentage_of_video_speech'] = 0.0
                
            if d['segment_count'] > 0 and d['total_speech_duration'] is not None:
                d['average_segment_duration'] = round(d['total_speech_duration'] / d['segment_count'], 2)
            else:
                d['average_segment_duration'] = 0.0
                
            # Round duration and timestamps
            if d['total_speech_duration'] is not None:
                d['total_speech_duration'] = round(d['total_speech_duration'], 2)
            if d['first_timestamp'] is not None:
                d['first_timestamp'] = round(d['first_timestamp'], 2)
            if d['last_timestamp'] is not None:
                d['last_timestamp'] = round(d['last_timestamp'], 2)
                
            results.append(d)
            
    # Write to JSONL
    jsonl_path = derived_dir / "speaker_instances.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
    # Generate Markdown Report
    md_path = reports_dir / "speaker_instance_audit.md"
    
    total_instances = len(results)
    varsha_instances = sum(1 for r in results if r['raw_label'] == 'Varsha Rekhate')
    unknown_instances = total_instances - varsha_instances
    
    total_speech = sum(r['total_speech_duration'] or 0 for r in results)
    varsha_speech = sum(r['total_speech_duration'] or 0 for r in results if r['raw_label'] == 'Varsha Rekhate')
    
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Speaker Instance Audit\n\n")
        f.write("## Overview\n\n")
        f.write(f"- **Total Speaker Instances:** {total_instances}\n")
        f.write(f"- **'Varsha Rekhate' Instances:** {varsha_instances}\n")
        f.write(f"- **Unresolved Instances:** {unknown_instances}\n")
        f.write(f"- **Total Speech Duration:** {total_speech/3600:.2f} hours\n")
        f.write(f"- **Varsha-Labeled Speech:** {varsha_speech/3600:.2f} hours ({(varsha_speech/total_speech*100) if total_speech > 0 else 0:.1f}%)\n\n")
        
        f.write("## Top Unresolved Speaker Instances (by duration)\n\n")
        f.write("| Speaker Instance | Video | Raw Label | Segments | Utterances | Duration (s) | % of Video |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        
        unresolved = [r for r in results if r['raw_label'] != 'Varsha Rekhate']
        unresolved.sort(key=lambda x: x['total_speech_duration'] or 0, reverse=True)
        
        for r in unresolved[:50]:
            f.write(f"| `{r['speaker_instance_id']}` | `{r['video_id']}` | {r['raw_label']} | {r['segment_count']} | {r['utterance_count']} | {r['total_speech_duration']} | {r['percentage_of_video_speech']}% |\n")
            
    print(f"Audit complete. Processed {total_instances} instances.")
    print(f"Results written to {jsonl_path} and {md_path}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_audit(args.base)
