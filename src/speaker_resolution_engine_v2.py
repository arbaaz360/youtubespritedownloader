import json
from pathlib import Path
import numpy as np

def get_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

def run_resolution_v2(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    reports_dir = base_dir / "reports"
    
    # Load new thresholds
    with open(derived_dir / "speaker_thresholds_v2.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    
    auto_thresh = config["thresholds"]["SAFE_AUTO_ATTRIBUTION"]
    review_thresh = config["thresholds"]["REVIEW_REQUIRED"]
    
    # Load V1 resolutions to compare
    v1_res = {}
    with open(derived_dir / "speaker_identity_resolutions.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            v1_res[d['speaker_instance_id']] = d
            
    # Process each resolution
    v2_resolutions = []
    unknown_to_varsha_report = []
    label_conflicts_report = []
    
    for iid, r1 in v1_res.items():
        r2 = dict(r1) # clone
        sim = r1['evidence'].get('voice_similarity_to_varsha')
        
        old_status = r1['resolution_status']
        r2['previous_resolution_status'] = old_status
        r2['threshold_profile'] = "varsha_precision_v2"
        
        # Determine new status for Varsha candidates
        if r1['canonical_person_id'] == 'person_varsha_rekhate' or (r1['raw_label'] == 'Varsha Rekhate'):
            # It's evaluated against Varsha thresholds
            if sim is not None and sim >= auto_thresh:
                r2['knowledge_attribution_status'] = "SAFE_AUTO_ATTRIBUTION"
                r2['canonical_person_id'] = 'person_varsha_rekhate'
            elif sim is not None and sim >= review_thresh:
                r2['knowledge_attribution_status'] = "REVIEW_REQUIRED"
                r2['canonical_person_id'] = 'person_varsha_rekhate'
            else:
                r2['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
                if r1['raw_label'] != 'Varsha Rekhate':
                    r2['canonical_person_id'] = None
                # If raw_label IS Varsha, we keep it but it's DO_NOT_ATTRIBUTE
                
            # If it was an unknown->varsha upgrade in v1, track it
            if r1['raw_label'] != 'Varsha Rekhate' and old_status in ['HIGH_CONFIDENCE', 'PROBABLE']:
                unknown_to_varsha_report.append({
                    "speaker_instance_id": iid,
                    "video_id": r1['video_id'],
                    "similarity": sim,
                    "old_status": old_status,
                    "new_status": r2['knowledge_attribution_status']
                })
                
            # If it is a Varsha label but similarity is low, it's a conflict
            if r1['raw_label'] == 'Varsha Rekhate' and (sim is None or sim < auto_thresh):
                conflict_type = "STILL_AMBIGUOUS"
                if sim is not None and sim < 0.40:
                    conflict_type = "ACOUSTIC_RESULT_LIKELY_UNRELIABLE" if r1['evidence']['usable_audio_seconds'] < 2.0 else "RAW_LABEL_LIKELY_WRONG"
                elif sim is not None and sim >= review_thresh:
                    conflict_type = "OVERLAP_OR_BAD_AUDIO"
                    
                label_conflicts_report.append({
                    "speaker_instance_id": iid,
                    "video_id": r1['video_id'],
                    "similarity": sim,
                    "conflict_type": conflict_type,
                    "audio_sec": r1['evidence']['usable_audio_seconds']
                })
        else:
            # Not Varsha and not previously resolved to Varsha
            if r1['canonical_person_id']:
                # It belongs to a cluster
                r2['knowledge_attribution_status'] = "CLUSTER_PENDING_VALIDATION"
            else:
                r2['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
                
        v2_resolutions.append(r2)
        
    # Write unknown->Varsha report
    with open(reports_dir / "unknown_to_varsha_revalidation.md", "w", encoding="utf-8") as f:
        f.write("# Unknown to Varsha Revalidation\n\n")
        safe_c = sum(1 for x in unknown_to_varsha_report if x['new_status'] == 'SAFE_AUTO_ATTRIBUTION')
        review_c = sum(1 for x in unknown_to_varsha_report if x['new_status'] == 'REVIEW_REQUIRED')
        reject_c = sum(1 for x in unknown_to_varsha_report if x['new_status'] == 'DO_NOT_ATTRIBUTE')
        
        f.write(f"- **SAFE_AUTO_ATTRIBUTION:** {safe_c}\n")
        f.write(f"- **REVIEW_REQUIRED:** {review_c}\n")
        f.write(f"- **DO_NOT_ATTRIBUTE:** {reject_c}\n\n")
        
        f.write("| Instance ID | Video ID | Similarity | Old Status | New Status | Reason |\n")
        f.write("|---|---|---|---|---|---|\n")
        for x in unknown_to_varsha_report:
            if x['new_status'] != 'SAFE_AUTO_ATTRIBUTION':
                reason = f"Similarity {x['similarity']:.3f} < {auto_thresh}"
                f.write(f"| {x['speaker_instance_id']} | {x['video_id']} | {x['similarity']:.3f} | {x['old_status']} | {x['new_status']} | {reason} |\n")
                
    # Write Label Conflicts V2
    with open(reports_dir / "speaker_label_conflicts_v2.md", "w", encoding="utf-8") as f:
        f.write("# Speaker Label Conflicts V2\n\n")
        f.write("These instances have `raw_label == 'Varsha Rekhate'` but failed the new SAFE AUTO threshold.\n\n")
        f.write("| Instance ID | Video ID | Similarity | Usable Audio | Conflict Classification |\n")
        f.write("|---|---|---|---|---|\n")
        for x in label_conflicts_report:
            sim_str = f"{x['similarity']:.3f}" if x['similarity'] is not None else "None"
            f.write(f"| {x['speaker_instance_id']} | {x['video_id']} | {sim_str} | {x['audio_sec']}s | {x['conflict_type']} |\n")
            
    # Cluster Validation
    embeddings_cache_path = derived_dir / "speaker_embeddings.npz"
    npz = np.load(embeddings_cache_path)
    embeddings = {k: npz[k] for k in npz.files}
    
    cluster_validation = []
    with open(derived_dir / "speaker_clusters.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            cid = c['cluster_id']
            members = c['member_speaker_instances']
            
            # calculate within-cluster similarity
            embs = [embeddings[m] for m in members if m in embeddings]
            if len(embs) > 1:
                sims = []
                for i in range(len(embs)):
                    for j in range(i+1, len(embs)):
                        sims.append(get_cosine_similarity(embs[i], embs[j]))
                
                mean_sim = float(np.mean(sims))
                min_sim = float(np.min(sims))
                
                status = "STABLE"
                if min_sim < 0.60:
                    status = "WEAK"
                elif min_sim < 0.70:
                    status = "REVIEW_REQUIRED"
                    
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": mean_sim,
                    "min_sim": min_sim,
                    "status": status,
                    "members": members
                })
            else:
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": 1.0,
                    "min_sim": 1.0,
                    "status": "WEAK",
                    "members": members
                })
                
    with open(reports_dir / "unknown_cluster_validation.md", "w", encoding="utf-8") as f:
        f.write("# Unknown Cluster Validation\n\n")
        f.write("| Cluster ID | Members | Mean Sim | Min Sim | Status |\n")
        f.write("|---|---|---|---|---|\n")
        for cv in cluster_validation:
            f.write(f"| {cv['cluster_id']} | {cv['member_count']} | {cv['mean_sim']:.3f} | {cv['min_sim']:.3f} | {cv['status']} |\n")
            
    # Update cluster statuses in v2 resolutions
    stable_clusters = {cv['cluster_id'] for cv in cluster_validation if cv['status'] == 'STABLE'}
    for r in v2_resolutions:
        if r['knowledge_attribution_status'] == "CLUSTER_PENDING_VALIDATION":
            cid = r['canonical_person_id']
            if cid in stable_clusters:
                r['knowledge_attribution_status'] = "SAFE_AUTO_ATTRIBUTION"
            else:
                r['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
                
    # Write V2 resolutions
    with open(derived_dir / "speaker_identity_resolutions_v2.jsonl", "w", encoding="utf-8") as f:
        for r in v2_resolutions:
            f.write(json.dumps(r) + "\n")
            
    # Write Validated clusters
    with open(derived_dir / "validated_speaker_clusters.jsonl", "w", encoding="utf-8") as f:
        for cv in cluster_validation:
            f.write(json.dumps(cv) + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_resolution_v2(args.base)
