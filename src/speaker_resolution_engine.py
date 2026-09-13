import sqlite3
import json
from pathlib import Path
import os
import numpy as np
from src.database import CorpusDatabase
import scipy.cluster.hierarchy as sch

def get_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

def run_resolution_engine(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    canonical_dir = base_dir / "data" / "canonical"
    canonical_dir.mkdir(exist_ok=True, parents=True)
    reports_dir = base_dir / "reports"
    
    # Load configuration
    thresholds_path = derived_dir / "speaker_thresholds.json"
    if not thresholds_path.exists():
        print("Thresholds not found. Run calibration first.")
        return
        
    with open(thresholds_path, "r", encoding="utf-8") as f:
        config = json.load(f)
        
    t_high = config['thresholds']['HIGH_CONFIDENCE']
    t_prob = config['thresholds']['PROBABLE']
    t_reject = config['thresholds']['AMBIGUOUS_LOWER_BOUND']
    
    # Load embeddings and manifests
    embeddings_cache_path = derived_dir / "speaker_embeddings.npz"
    npz = np.load(embeddings_cache_path)
    embeddings = {k: npz[k] for k in npz.files}
    
    instance_manifest_path = derived_dir / "speaker_instance_embeddings_manifest.jsonl"
    instances = []
    with open(instance_manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            instances.append(json.loads(line))
            
    # Lookup dictionaries for evidence
    inst_usable_audio = {i['speaker_instance_id']: i['usable_audio_seconds'] for i in instances}
    inst_sample_count = {i['speaker_instance_id']: i['embedding_sample_count'] for i in instances}
    
    # Load High-Confidence Varsha references to build the global anchor centroid
    varsha_segs = []
    with open(derived_dir / "varsha_reference_segments.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            varsha_segs.append(json.loads(line))
            
    varsha_pool = [embeddings[s['segment_id']] for s in varsha_segs if s['segment_id'] in embeddings]
    if not varsha_pool:
        print("No Varsha embeddings available for centroid.")
        return
        
    global_varsha_centroid = np.mean(varsha_pool, axis=0)
    
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    with db.conn:
        cursor = db.conn.cursor()
        cursor.execute("SELECT speaker_instance_id, video_id, raw_label FROM speaker_instances")
        instance_metadata_list = cursor.fetchall()
        
    instance_metadata = {row['speaker_instance_id']: row for row in instance_metadata_list}
    
    # The requirement: EVERY SINGLE speaker instance must have a resolution record.
    # Total instances = len(instance_metadata_list) (703)
    
    resolutions = []
    conflicts = []
    unresolved_embs = []
    unresolved_meta = []
    
    resolutions_map = {} # speaker_instance_id -> record
    
    # 1. Resolve to Varsha
    for inst_id, meta in instance_metadata.items():
        raw_label = meta['raw_label']
        video_id = meta['video_id']
        
        if inst_id not in embeddings:
            # Missing embedding (no usable audio)
            resolutions_map[inst_id] = {
                "speaker_instance_id": inst_id,
                "video_id": video_id,
                "raw_label": raw_label,
                "canonical_person_id": None,
                "resolution_status": "UNRESOLVED",
                "confidence": None,
                "evidence": {
                    "reason": "Missing embedding (no usable audio)"
                }
            }
            continue
            
        emb = embeddings[inst_id]
        sim = get_cosine_similarity(emb, global_varsha_centroid)
        
        match_cat = None
        if sim >= t_high:
            match_cat = "HIGH_CONFIDENCE"
        elif sim >= t_prob:
            match_cat = "PROBABLE"
        elif sim >= t_reject:
            match_cat = "AMBIGUOUS"
        else:
            match_cat = "REJECTED"
            
        # Detect Conflicts (Phase 10)
        if raw_label == 'Varsha Rekhate' and match_cat in ('REJECTED', 'AMBIGUOUS'):
            conflicts.append({
                "speaker_instance_id": inst_id,
                "video_id": video_id,
                "raw_label": raw_label,
                "similarity_to_varsha": sim,
                "category": match_cat,
                "reason_for_concern": "Raw label claims Varsha but acoustic similarity is low."
            })
            
        if match_cat in ('HIGH_CONFIDENCE', 'PROBABLE'):
            resolutions_map[inst_id] = {
                "speaker_instance_id": inst_id,
                "video_id": video_id,
                "raw_label": raw_label,
                "canonical_person_id": "person_varsha_rekhate",
                "resolution_status": match_cat,
                "confidence": round(sim, 3),
                "evidence": {
                    "voice_similarity_to_varsha": round(sim, 3),
                    "usable_audio_seconds": inst_usable_audio.get(inst_id, 0),
                    "embedding_sample_count": inst_sample_count.get(inst_id, 0),
                    "reference_support_count": len(varsha_pool)
                }
            }
        else:
            unresolved_embs.append(emb)
            unresolved_meta.append(meta)
            
    # 2. Cluster remaining unknown voices (Phase 11)
    person_records = [
        {
            "person_id": "person_varsha_rekhate", 
            "canonical_name": "Varsha Rekhate", 
            "identity_status": "CONFIRMED"
        }
    ]
    
    speaker_clusters = []
    
    if unresolved_embs:
        sim_matrix = np.zeros((len(unresolved_embs), len(unresolved_embs)))
        for i in range(len(unresolved_embs)):
            for j in range(i, len(unresolved_embs)):
                sim = get_cosine_similarity(unresolved_embs[i], unresolved_embs[j])
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim
                
        dist_matrix = 1.0 - sim_matrix
        np.fill_diagonal(dist_matrix, 0)
        condensed_dist = dist_matrix[np.triu_indices(len(unresolved_embs), 1)]
        condensed_dist = np.clip(condensed_dist, 0, None)
        
        Z = sch.linkage(condensed_dist, method='average')
        labels = sch.fcluster(Z, t=0.35, criterion='distance')
        
        clusters = {}
        for idx, cluster_id in enumerate(labels):
            clusters.setdefault(cluster_id, []).append(idx)
            
        cluster_counter = 1
        for cid, indices in clusters.items():
            member_insts = [unresolved_meta[idx]['speaker_instance_id'] for idx in indices]
            if len(indices) > 1:
                person_id = f"person_cluster_{cluster_counter:03d}"
                person_records.append({
                    "person_id": person_id,
                    "canonical_name": None,
                    "identity_status": "UNRESOLVED"
                })
                
                speaker_clusters.append({
                    "cluster_id": person_id,
                    "member_speaker_instances": member_insts
                })
                
                for idx in indices:
                    inst_id = unresolved_meta[idx]['speaker_instance_id']
                    meta = unresolved_meta[idx]
                    emb = unresolved_embs[idx]
                    resolutions_map[inst_id] = {
                        "speaker_instance_id": inst_id,
                        "video_id": meta['video_id'],
                        "raw_label": meta['raw_label'],
                        "canonical_person_id": person_id,
                        "resolution_status": "PROBABLE", # It's probable they belong to this cluster
                        "confidence": None,
                        "evidence": {
                            "cluster_member_count": len(indices),
                            "usable_audio_seconds": inst_usable_audio.get(inst_id, 0),
                            "embedding_sample_count": inst_sample_count.get(inst_id, 0)
                        }
                    }
                cluster_counter += 1
            else:
                # Singleton cluster
                idx = indices[0]
                inst_id = unresolved_meta[idx]['speaker_instance_id']
                meta = unresolved_meta[idx]
                resolutions_map[inst_id] = {
                    "speaker_instance_id": inst_id,
                    "video_id": meta['video_id'],
                    "raw_label": meta['raw_label'],
                    "canonical_person_id": None,
                    "resolution_status": "UNRESOLVED",
                    "confidence": None,
                    "evidence": {
                        "usable_audio_seconds": inst_usable_audio.get(inst_id, 0),
                        "reason": "No acoustic peers found"
                    }
                }
                
    # 3. Output files
    # Ensure exactly N resolutions are output
    final_resolutions = list(resolutions_map.values())
    
    resolutions_path = derived_dir / "speaker_identity_resolutions.jsonl"
    with open(resolutions_path, "w", encoding="utf-8") as f:
        for r in final_resolutions:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
    persons_path = canonical_dir / "persons.jsonl"
    with open(persons_path, "w", encoding="utf-8") as f:
        for p in person_records:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            
    clusters_path = derived_dir / "speaker_clusters.jsonl"
    with open(clusters_path, "w", encoding="utf-8") as f:
        for c in speaker_clusters:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
            
    # Conflicts report
    conflicts_path = reports_dir / "speaker_label_conflicts.md"
    with open(conflicts_path, "w", encoding="utf-8") as f:
        f.write("# Speaker Label Conflicts\n\n")
        f.write("Instances where `raw_label` is 'Varsha Rekhate' but embeddings reject the match.\n\n")
        f.write("| Speaker Instance | Video | Similarity | Category | Reason |\n")
        f.write("|---|---|---|---|---|\n")
        for c in conflicts:
            f.write(f"| `{c['speaker_instance_id']}` | `{c['video_id']}` | {c['similarity_to_varsha']:.3f} | {c['category']} | {c['reason_for_concern']} |\n")
            
    print(f"Resolution Engine complete. Found {len(final_resolutions)} total resolution records for {len(instance_metadata)} source instances.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_resolution_engine(args.base)
