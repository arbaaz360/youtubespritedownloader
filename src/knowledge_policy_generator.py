import json
from pathlib import Path
from collections import defaultdict
from src.database import CorpusDatabase
import datetime

def generate_policy_and_coverage(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    reports_dir = base_dir / "reports"
    config_dir = base_dir / "config"
    config_dir.mkdir(exist_ok=True, parents=True)
    
    # Write Policy Config
    policy = {
        "varsha": {
            "auto_attribute_statuses": ["SAFE_AUTO_ATTRIBUTION"],
            "review_only_statuses": ["REVIEW_REQUIRED"],
            "never_auto_attribute_statuses": ["DO_NOT_ATTRIBUTE", "UNRESOLVED", "CLUSTER_PENDING_VALIDATION", "MUSIC_OR_SONG", "EXCLUDED_SHORT"]
        }
    }
    with open(config_dir / "knowledge_speaker_policy.json", "w", encoding="utf-8") as f:
        json.dump(policy, f, indent=2)
        
    # Calculate Coverage
    v3_resolutions = {}
    with open(derived_dir / "speaker_identity_resolutions_v3.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            v3_resolutions[d['speaker_instance_id']] = d
            
    db = CorpusDatabase(base_dir / "data" / "vlog_corpus.sqlite")
    with db.conn:
        cursor = db.conn.cursor()
        cursor.execute("SELECT speaker_instance_id, video_id FROM speaker_instances")
        instance_meta = cursor.fetchall()
        
        cursor.execute("SELECT video_id, upload_date FROM videos")
        video_dates = {row['video_id']: row['upload_date'] for row in cursor.fetchall()}
        
        cursor.execute("SELECT start, end, speaker_instance_id FROM segments")
        segments = cursor.fetchall()
        
    duration_per_instance = defaultdict(float)
    for s in segments:
        if s['end'] and s['start']:
            duration_per_instance[s['speaker_instance_id']] += (s['end'] - s['start'])
            
    # Aggregates
    total_speech = sum(duration_per_instance.values())
    
    varsha_safe = 0.0
    varsha_review = 0.0
    varsha_rejected = 0.0
    stable_cluster = 0.0
    music_or_song = 0.0
    excluded_short = 0.0
    unresolved = 0.0
    
    # For temporal stability check
    # We will track the average similarity of SAFE / REVIEW Varsha instances per year
    yearly_sims = defaultdict(list)
    
    for iid, dur in duration_per_instance.items():
        if iid not in v3_resolutions:
            continue
            
        r = v3_resolutions[iid]
        status = r['knowledge_attribution_status']
        vid = r['video_id']
        upload = video_dates.get(vid)
        year = upload[:4] if upload else "Unknown"
        
        sim = r.get('voice_similarity_to_varsha', r.get('evidence', {}).get('voice_similarity_to_varsha'))
        
        if r['canonical_person_id'] == 'person_varsha_rekhate' and sim is not None:
            yearly_sims[year].append(sim)
            
        if status == "SAFE_AUTO_ATTRIBUTION" and r['canonical_person_id'] == 'person_varsha_rekhate':
            varsha_safe += dur
        elif status == "REVIEW_REQUIRED" and r['canonical_person_id'] == 'person_varsha_rekhate':
            varsha_review += dur
        elif status == "SAFE_AUTO_ATTRIBUTION" and r['canonical_person_id'] != 'person_varsha_rekhate':
            stable_cluster += dur
        elif status == "MUSIC_OR_SONG":
            music_or_song += dur
        elif status == "EXCLUDED_SHORT":
            excluded_short += dur
        elif status == "DO_NOT_ATTRIBUTE" and r['canonical_person_id'] == 'person_varsha_rekhate':
            varsha_rejected += dur
        else:
            unresolved += dur
            
    with open(reports_dir / "speech_duration_reconciliation.md", "w", encoding="utf-8") as f:
        f.write("# Speech Duration Reconciliation V3\n\n")
        f.write(f"**Total Canonical Speech (sum of segment_end - segment_start):** {total_speech/3600:.2f} h\n\n")
        
        f.write(f"- Safe Varsha attribution: {varsha_safe/3600:.2f} h ({(varsha_safe/total_speech)*100:.1f}%)\n")
        f.write(f"- Review-only Varsha: {varsha_review/3600:.2f} h ({(varsha_review/total_speech)*100:.1f}%)\n")
        f.write(f"- Varsha rejected (DO_NOT_ATTRIBUTE): {varsha_rejected/3600:.2f} h ({(varsha_rejected/total_speech)*100:.1f}%)\n")
        f.write(f"- Stable other-person attribution: {stable_cluster/3600:.2f} h ({(stable_cluster/total_speech)*100:.1f}%)\n")
        f.write(f"- Music or Song (eliminated): {music_or_song/3600:.2f} h ({(music_or_song/total_speech)*100:.1f}%)\n")
        f.write(f"- YouTube Shorts (eliminated): {excluded_short/3600:.2f} h ({(excluded_short/total_speech)*100:.1f}%)\n")
        f.write(f"- Unresolved/Other: {unresolved/3600:.2f} h ({(unresolved/total_speech)*100:.1f}%)\n\n")
        
        f.write("## Model Temporal Stability Check\n\n")
        f.write("Average cosine similarity of Varsha-candidate instances grouped by video upload year:\n\n")
        f.write("| Year | Candidate Count | Mean Similarity |\n")
        f.write("|---|---|---|\n")
        for year in sorted(yearly_sims.keys()):
            sims = yearly_sims[year]
            if len(sims) > 0:
                f.write(f"| {year} | {len(sims)} | {sum(sims)/len(sims):.3f} |\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    generate_policy_and_coverage(args.base)
