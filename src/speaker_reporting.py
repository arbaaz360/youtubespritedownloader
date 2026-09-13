import json
from pathlib import Path
from src.database import CorpusDatabase

def run_reporting(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    canonical_dir = base_dir / "data" / "canonical"
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)
    
    # 1. Load Data
    resolutions = []
    with open(derived_dir / "speaker_identity_resolutions.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            resolutions.append(json.loads(line))
            
    persons = []
    with open(canonical_dir / "persons.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            persons.append(json.loads(line))
            
    varsha_segs = []
    with open(derived_dir / "varsha_reference_segments.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            varsha_segs.append(json.loads(line))
            
    clusters = []
    if (derived_dir / "speaker_clusters.jsonl").exists():
        with open(derived_dir / "speaker_clusters.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                clusters.append(json.loads(line))
                
    db = CorpusDatabase(base_dir / "data" / "vlog_corpus.sqlite")
    
    # 2. Compute Summary Metrics
    total_instances = len(resolutions)
    resolved_varsha = [r for r in resolutions if r['canonical_person_id'] == 'person_varsha_rekhate']
    
    already_labeled_varsha = [r for r in resolved_varsha if r['raw_label'] == 'Varsha Rekhate']
    previously_unknown_varsha = [r for r in resolved_varsha if r['raw_label'] != 'Varsha Rekhate']
    
    resolved_clusters = [r for r in resolutions if r['canonical_person_id'] and r['canonical_person_id'].startswith('person_cluster')]
    still_unresolved = [r for r in resolutions if r['canonical_person_id'] is None]
    
    total_usable_audio = sum(r.get('evidence', {}).get('usable_audio_seconds', 0) for r in resolutions)
    varsha_usable_audio = sum(r.get('evidence', {}).get('usable_audio_seconds', 0) for r in resolved_varsha)
    unresolved_audio = sum(r.get('evidence', {}).get('usable_audio_seconds', 0) for r in still_unresolved)
    
    with open(reports_dir / "speaker_identity_summary.md", "w", encoding="utf-8") as f:
        f.write("# Speaker Identity Summary\n\n")
        f.write(f"Speaker instances total:                  {total_instances}\n\n")
        f.write(f"Resolved as Varsha:                       {len(resolved_varsha)}\n")
        f.write(f"Already-labelled Varsha validated:        {len(already_labeled_varsha)}\n")
        f.write(f"Previously unknown → Varsha:              {len(previously_unknown_varsha)}\n\n")
        f.write(f"Resolved to recurring unknown clusters:   {len(resolved_clusters)}\n")
        f.write(f"Still unresolved:                         {len(still_unresolved)}\n\n")
        
        f.write(f"Speech duration total:                    {total_usable_audio/3600:.2f} hours\n")
        p_varsha = (varsha_usable_audio / total_usable_audio * 100) if total_usable_audio else 0
        p_unres = (unresolved_audio / total_usable_audio * 100) if total_usable_audio else 0
        f.write(f"Speech attributed to Varsha:              {p_varsha:.2f}%\n")
        f.write(f"Speech unresolved:                        {p_unres:.2f}%\n\n")
        
        # Pull holdout metrics from existing report if it exists
        holdout_path = reports_dir / "varsha_holdout_validation.md"
        precision, recall, fpr = "N/A", "N/A", "N/A"
        if holdout_path.exists():
            with open(holdout_path, "r", encoding="utf-8") as hf:
                for line in hf:
                    if "**Precision:**" in line: precision = line.split("**Precision:**")[1].strip()
                    if "**Recall:**" in line: recall = line.split("**Recall:**")[1].strip()
                    if "**False Positive Rate (FPR):**" in line: fpr = line.split("**False Positive Rate (FPR):**")[1].strip()
                    
        f.write(f"Varsha holdout precision:                 {precision}\n")
        f.write(f"Varsha holdout recall:                    {recall}\n")
        f.write(f"Varsha false-positive rate:               {fpr}\n")

    # 3. Varsha Reference Set Report
    with open(reports_dir / "varsha_reference_set.md", "w", encoding="utf-8") as f:
        f.write("# Varsha Reference Set\n\n")
        f.write(f"Total reference segments used: {len(varsha_segs)}\n")
        videos = set(s['video_id'] for s in varsha_segs)
        f.write(f"Unique source videos: {len(videos)}\n")

    # 4. Recurring Unknown Clusters
    with open(reports_dir / "recurring_unknown_clusters.md", "w", encoding="utf-8") as f:
        f.write("# Recurring Unknown Clusters\n\n")
        for c in clusters:
            f.write(f"## {c['cluster_id']}\n")
            f.write(f"- Member instances: {len(c['member_speaker_instances'])}\n")
            for inst in c['member_speaker_instances']:
                f.write(f"  - `{inst}`\n")
            f.write("\n")
            
    # 5. Unresolved Speakers
    with open(reports_dir / "unresolved_speakers.md", "w", encoding="utf-8") as f:
        f.write("# Unresolved Speakers (Singletons)\n\n")
        f.write(f"Total: {len(still_unresolved)}\n\n")
        for u in still_unresolved:
            f.write(f"- `{u['speaker_instance_id']}` (Video: `{u['video_id']}`) - Reason: {u.get('evidence', {}).get('reason', 'N/A')}\n")
            
    # 6. Varsha Resolution Results
    with open(reports_dir / "varsha_resolution_results.md", "w", encoding="utf-8") as f:
        f.write("# Varsha Resolution Results\n\n")
        f.write(f"Total Varsha instances: {len(resolved_varsha)}\n\n")
        
    # 7. Speaker Review Queue
    with db.conn:
        cursor = db.conn.cursor()
        
        review_queue = []
        for r in resolutions:
            status = r.get('resolution_status')
            raw_label = r.get('raw_label')
            reason = None
            
            if status == 'PROBABLE' and r.get('canonical_person_id') == 'person_varsha_rekhate':
                reason = "Borderline Varsha match"
            elif status in ('AMBIGUOUS', 'REJECTED') and raw_label == 'Varsha Rekhate':
                reason = "Conflict with raw label"
                
            if reason:
                cursor.execute("SELECT min(start), max(end) FROM utterances WHERE speaker_instance_id = ?", (r['speaker_instance_id'],))
                t_row = cursor.fetchone()
                
                cursor.execute("SELECT text_raw_joined FROM utterances WHERE speaker_instance_id = ? ORDER BY start LIMIT 3", (r['speaker_instance_id'],))
                text_rows = cursor.fetchall()
                excerpt = " ".join([row['text_raw_joined'] for row in text_rows])
                
                cursor.execute("SELECT title FROM videos WHERE video_id = ?", (r['video_id'],))
                title_row = cursor.fetchone()
                title = title_row['title'] if title_row else "Unknown"
                
                review_queue.append({
                    "video_id": r['video_id'],
                    "video_title": title,
                    "speaker_instance_id": r['speaker_instance_id'],
                    "raw_label": raw_label,
                    "timestamp_range": [t_row[0], t_row[1]],
                    "transcript_excerpt": excerpt,
                    "candidate_person": r.get('canonical_person_id'),
                    "voice_similarity": r.get('confidence'),
                    "resolution_status": status,
                    "reason_for_review": reason
                })
                
    with open(reports_dir / "speaker_review_queue.jsonl", "w", encoding="utf-8") as f:
        for rq in review_queue:
            f.write(json.dumps(rq, ensure_ascii=False) + "\n")
            
    print("Reporting complete.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_reporting(args.base)
