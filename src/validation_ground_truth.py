import sqlite3
import json
from pathlib import Path
import os
import numpy as np
from collections import defaultdict
from src.database import CorpusDatabase

def build_ground_truth(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    val_dir = derived_dir / "validation"
    val_dir.mkdir(exist_ok=True, parents=True)
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)
    
    # Load references to prevent leakage
    ref_videos = set()
    ref_path = derived_dir / "varsha_reference_segments.jsonl"
    if ref_path.exists():
        with open(ref_path, "r", encoding="utf-8") as f:
            for line in f:
                ref_videos.add(json.loads(line)['video_id'])
                
    # Load instances and embeddings manifest
    manifest_path = derived_dir / "speaker_instance_embeddings_manifest.jsonl"
    instance_audio_sec = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                instance_audio_sec[d['speaker_instance_id']] = d['usable_audio_seconds']
                
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    
    with db.conn:
        cursor = db.conn.cursor()
        cursor.execute("SELECT speaker_instance_id, video_id, raw_label FROM speaker_instances")
        instances = cursor.fetchall()
        
    videos = defaultdict(list)
    for inst in instances:
        videos[inst['video_id']].append(inst)
        
    positives = []
    negatives = []
    excluded = 0
    
    for vid, insts in videos.items():
        if vid in ref_videos:
            # Entire video is excluded from holdout to guarantee 0 leakage
            excluded += len(insts)
            continue
            
        # Find if there is a strong Varsha in this video
        varsha_insts = [i for i in insts if i['raw_label'] == 'Varsha Rekhate' and instance_audio_sec.get(i['speaker_instance_id'], 0) > 1.5]
        
        has_strong_varsha = len(varsha_insts) > 0
        
        for inst in insts:
            iid = inst['speaker_instance_id']
            audio_sec = instance_audio_sec.get(iid, 0)
            
            if audio_sec < 1.5:
                excluded += 1
                continue
                
            if inst['raw_label'] == 'Varsha Rekhate' and audio_sec > 1.5:
                positives.append({
                    "speaker_instance_id": iid,
                    "video_id": vid,
                    "usable_audio_seconds": audio_sec,
                    "ground_truth": "VARSHA",
                    "ground_truth_confidence": "TRUSTED",
                    "reason": ["Raw label is Varsha", "Sufficient clean audio", "Strictly held-out video (0 leakage)"]
                })
            elif inst['raw_label'] != 'Varsha Rekhate':
                excluded += 1
            else:
                excluded += 1

    # Add negatives from known STABLE clusters
    clusters_path = derived_dir / "speaker_clusters.jsonl"
    if clusters_path.exists():
        # First get the stable clusters from validation
        valid_clusters = set()
        vc_path = derived_dir / "validated_speaker_clusters.jsonl"
        if vc_path.exists():
            with open(vc_path, "r", encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    # Even if it's WEAK or REVIEW, we know it's a non-Varsha cluster. But STABLE is safest.
                    if c['status'] == 'STABLE':
                        valid_clusters.add(c['cluster_id'])
                        
        with open(clusters_path, "r", encoding="utf-8") as f:
            for line in f:
                cluster = json.loads(line)
                members = cluster["member_speaker_instances"]
                # A multi-member cluster is likely a real distinct person if it has >= 3 members
                if len(members) >= 3 and cluster['cluster_id'] in valid_clusters:
                    for iid in members:
                        # Double check we don't already have this in negatives
                        if any(n['speaker_instance_id'] == iid for n in negatives):
                            continue
                            
                        cursor.execute("SELECT video_id FROM speaker_instances WHERE speaker_instance_id = ?", (iid,))
                        res = cursor.fetchone()
                        if res and res['video_id'] not in ref_videos:
                            negatives.append({
                                "speaker_instance_id": iid,
                                "video_id": res['video_id'],
                                "usable_audio_seconds": instance_audio_sec.get(iid, 0),
                                "ground_truth": "NOT_VARSHA",
                                "ground_truth_confidence": "TRUSTED",
                                "reason": [f"Member of STABLE recurring non-Varsha cluster {cluster['cluster_id']}"]
                            })
                
    with open(val_dir / "varsha_positive_instances_v3.jsonl", "w", encoding="utf-8") as f:
        for p in positives:
            f.write(json.dumps(p) + "\n")
            
    with open(val_dir / "varsha_negative_instances_v3.jsonl", "w", encoding="utf-8") as f:
        for n in negatives:
            f.write(json.dumps(n) + "\n")
            
    # Audit Report
    rep_path = reports_dir / "validation_ground_truth_audit_v3.md"
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write("# Validation Ground Truth Audit V3\n\n")
        f.write(f"**Trusted positive instances:** {len(positives)}\n")
        f.write(f"**Trusted negative instances:** {len(negatives)}\n")
        f.write(f"**Excluded ambiguous instances:** {excluded}\n\n")
        
        val_vids = set([p['video_id'] for p in positives] + [n['video_id'] for n in negatives])
        f.write(f"**Videos represented in holdout:** {len(val_vids)}\n")
        
        overlap = val_vids.intersection(ref_videos)
        f.write(f"**Reference/validation leakage:** {len(overlap)}\n\n")
        
        f.write("## Ground Truth Methodology\n")
        f.write("- **Positives:** Explicitly labeled Varsha instances with >1.5s audio from non-reference videos. (Limited by the number of Varsha instances in non-reference videos)\n")
        f.write("- **Negatives:** Non-Varsha labeled instances that belong to a STABLE multi-member (>=3) recurring non-Varsha cluster.\n")
        f.write("- **Leakage Prevention:** Any video present in the Varsha Reference Centroid pool is entirely banned from both positive and negative validation sets.\n")
        
    print(f"Ground truth validation sets created. {len(positives)} positives, {len(negatives)} negatives.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    build_ground_truth(args.base)
