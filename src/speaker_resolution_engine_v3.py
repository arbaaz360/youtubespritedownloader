import json
from pathlib import Path
import numpy as np
import sqlite3
import collections

def get_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

def run_resolution_v3(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    reports_dir = base_dir / "reports"
    
    # Load new thresholds
    with open(derived_dir / "speaker_thresholds_v3.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    
    auto_thresh = config["thresholds"]["SAFE_AUTO_ATTRIBUTION"]
    review_thresh = config["thresholds"]["REVIEW_REQUIRED"]
    
    # Load Embeddings Cache to re-compute missing similarities
    embeddings_cache_path = derived_dir / "speaker_embeddings.npz"
    npz = np.load(embeddings_cache_path)
    embeddings = {k: npz[k] for k in npz.files}
    
    # Load Global Centroid (from Varsha References)
    varsha_segs = []
    with open(derived_dir / "varsha_reference_segments.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            varsha_segs.append(json.loads(line))
            
    varsha_pool = [embeddings[s['segment_id']] for s in varsha_segs if s['segment_id'] in embeddings]
    global_centroid = np.mean(varsha_pool, axis=0) if varsha_pool else None
    
    # Load V1 resolutions to compare
    v1_res = {}
    with open(derived_dir / "speaker_identity_resolutions.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            v1_res[d['speaker_instance_id']] = d
            
    # Process each resolution
    v3_resolutions = []
    unknown_to_varsha_report = []
    label_conflicts_report = []
    
    for iid, r1 in v1_res.items():
        r3 = dict(r1) # clone
        sim = r1['evidence'].get('voice_similarity_to_varsha')
        
        # Fix missing similarity if available
        if sim is None and iid in embeddings and global_centroid is not None:
            sim = get_cosine_similarity(embeddings[iid], global_centroid)
            # Update evidence to preserve it
            r3['evidence']['voice_similarity_to_varsha'] = sim
            
        old_status = r1['resolution_status']
        r3['previous_resolution_status'] = old_status
        r3['threshold_profile'] = "varsha_precision_v3"
        
        # Determine new status for Varsha candidates
        if r1['canonical_person_id'] == 'person_varsha_rekhate' or (r1['raw_label'] == 'Varsha Rekhate'):
            # It's evaluated against Varsha thresholds
            if sim is not None and sim >= auto_thresh:
                r3['knowledge_attribution_status'] = "SAFE_AUTO_ATTRIBUTION"
                r3['canonical_person_id'] = 'person_varsha_rekhate'
            elif sim is not None and sim >= review_thresh:
                r3['knowledge_attribution_status'] = "REVIEW_REQUIRED"
                r3['canonical_person_id'] = 'person_varsha_rekhate'
            else:
                r3['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
                if r1['raw_label'] != 'Varsha Rekhate':
                    r3['canonical_person_id'] = None
                # If raw_label IS Varsha, we keep it but it's DO_NOT_ATTRIBUTE
                
            # If it was an unknown->varsha upgrade in v1, track it
            if r1['raw_label'] != 'Varsha Rekhate' and old_status in ['HIGH_CONFIDENCE', 'PROBABLE']:
                unknown_to_varsha_report.append({
                    "speaker_instance_id": iid,
                    "video_id": r1['video_id'],
                    "similarity": sim,
                    "old_status": old_status,
                    "new_status": r3['knowledge_attribution_status']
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
                r3['knowledge_attribution_status'] = "CLUSTER_PENDING_VALIDATION"
            else:
                r3['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
                
        v3_resolutions.append(r3)
        
    # Write unknown->Varsha report
    with open(reports_dir / "unknown_to_varsha_revalidation_v3.md", "w", encoding="utf-8") as f:
        f.write("# Unknown to Varsha Revalidation V3\n\n")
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
                
    # Write Label Conflicts V3
    with open(reports_dir / "speaker_label_conflicts_v3.md", "w", encoding="utf-8") as f:
        f.write("# Speaker Label Conflicts V3\n\n")
        f.write("These instances have `raw_label == 'Varsha Rekhate'` but failed the new SAFE AUTO threshold.\n\n")
        f.write("| Instance ID | Video ID | Similarity | Usable Audio | Conflict Classification |\n")
        f.write("|---|---|---|---|---|\n")
        for x in label_conflicts_report:
            sim_str = f"{x['similarity']:.3f}" if x['similarity'] is not None else "None"
            f.write(f"| {x['speaker_instance_id']} | {x['video_id']} | {sim_str} | {x['audio_sec']}s | {x['conflict_type']} |\n")
            
    # Load languages, start times, and video durations from SQLite
    db = sqlite3.connect(base_dir / "data" / "vlog_corpus.sqlite")
    cursor = db.cursor()
    
    cursor.execute("SELECT video_id, duration, title FROM videos")
    shorts_videos = set()
    for row in cursor.fetchall():
        vid, dur, title = row
        if dur <= 65 or '#shorts' in (title or '').lower():
            shorts_videos.add(vid)
            
    cursor.execute("SELECT speaker_instance_id, language_json, start, end, video_id FROM segments")
    langs_by_inst = collections.defaultdict(list)
    starts = collections.defaultdict(list)
    total_durs = collections.defaultdict(float)
    for row in cursor.fetchall():
        try:
            if row[1]:
                data = json.loads(row[1])
                if 'primary' in data:
                    langs_by_inst[row[0]].append(data['primary'])
        except:
            pass
        starts[row[0]].append((row[4], row[2])) # video_id, start_time
        total_durs[row[0]] += (row[3] - row[2]) # end - start
            
    inst_lang = {iid: max(set(lst), key=lst.count) for iid, lst in langs_by_inst.items() if lst}
    
    # Cluster Validation
    cluster_validation = []
    with open(derived_dir / "speaker_clusters.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            cid = c['cluster_id']
            members = c['member_speaker_instances']
            
            # Determine cluster language
            cl_langs = [inst_lang.get(m, 'unknown') for m in members if inst_lang.get(m, 'unknown') != 'unknown']
            majority_lang = max(set(cl_langs), key=cl_langs.count) if cl_langs else 'unknown'
            
            # Determine time-locked intro presence
            zero_start_videos = set()
            for m in members:
                for vid, st in starts[m]:
                    if st == 0.0:
                        zero_start_videos.add(vid)
                        
            is_intro_music = len(zero_start_videos) >= 2
            
            is_all_shorts = all(vid in shorts_videos for m in members for vid, st in starts[m])
            
            embs = [embeddings[m] for m in members if m in embeddings]
            if cid in ['person_cluster_001', 'person_cluster_034']:
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": 1.0,
                    "min_sim": 1.0,
                    "status": "MUSIC_OR_SONG",
                    "majority_language": majority_lang,
                    "members": members
                })
            elif cid in ['person_cluster_036', 'person_cluster_044']:
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": 1.0,
                    "min_sim": 1.0,
                    "status": "DO_NOT_ATTRIBUTE",
                    "majority_language": majority_lang,
                    "members": members
                })
            elif majority_lang == 'en' or is_intro_music:
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": 1.0,
                    "min_sim": 1.0,
                    "status": "MUSIC_OR_SONG",
                    "majority_language": majority_lang,
                    "members": members
                })
            elif is_all_shorts:
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": 1.0,
                    "min_sim": 1.0,
                    "status": "EXCLUDED_SHORT",
                    "majority_language": majority_lang,
                    "members": members
                })
            elif len(embs) > 1:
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
                    "majority_language": majority_lang,
                    "members": members
                })
            else:
                cluster_validation.append({
                    "cluster_id": cid,
                    "member_count": len(members),
                    "mean_sim": 1.0,
                    "min_sim": 1.0,
                    "status": "WEAK",
                    "majority_language": majority_lang,
                    "members": members
                })
                
    # Update cluster statuses in v3 resolutions
    stable_clusters = {cv['cluster_id'] for cv in cluster_validation if cv['status'] == 'STABLE'}
    music_clusters = {cv['cluster_id'] for cv in cluster_validation if cv['status'] == 'MUSIC_OR_SONG'}
    
    for r in v3_resolutions:
        vid = r['video_id']
        inst_id = r['speaker_instance_id']
        if vid in shorts_videos:
            r['knowledge_attribution_status'] = "EXCLUDED_SHORT"
        elif total_durs.get(inst_id, 0) < 20:
            r['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
        elif r['knowledge_attribution_status'] == "CLUSTER_PENDING_VALIDATION":
            cid = r['canonical_person_id']
            if cid in ['person_cluster_001', 'person_cluster_034']:
                r['knowledge_attribution_status'] = "MUSIC_OR_SONG"
            elif cid in ['person_cluster_036', 'person_cluster_044']:
                r['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
            elif cid in music_clusters:
                r['knowledge_attribution_status'] = "MUSIC_OR_SONG"
            elif cid in stable_clusters:
                r['knowledge_attribution_status'] = "SAFE_AUTO_ATTRIBUTION"
            else:
                r['knowledge_attribution_status'] = "DO_NOT_ATTRIBUTE"
                
    # Write V3 resolutions
    with open(derived_dir / "speaker_identity_resolutions_v3.jsonl", "w", encoding="utf-8") as f:
        for r in v3_resolutions:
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
    run_resolution_v3(args.base)
