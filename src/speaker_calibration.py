import sqlite3
import json
from pathlib import Path
import os
import numpy as np
import random
from src.database import CorpusDatabase

def get_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

def run_calibration(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    reports_dir = base_dir / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)
    
    embeddings_cache_path = derived_dir / "speaker_embeddings.npz"
    if not embeddings_cache_path.exists():
        print("Embeddings cache not found. Run embeddings script first.")
        return
        
    npz = np.load(embeddings_cache_path)
    embeddings = {k: npz[k] for k in npz.files}
    
    # Load High-Confidence Varsha references
    varsha_segs = []
    with open(derived_dir / "varsha_reference_segments.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            varsha_segs.append(json.loads(line))
            
    # Load instance embeddings for non-Varsha comparison
    instance_manifest_path = derived_dir / "speaker_instance_embeddings_manifest.jsonl"
    instances = []
    if instance_manifest_path.exists():
        with open(instance_manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                instances.append(json.loads(line))
                
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    with db.conn:
        cursor = db.conn.cursor()
        cursor.execute("SELECT speaker_instance_id, video_id, raw_label FROM speaker_instances")
        instance_metadata = {row['speaker_instance_id']: row for row in cursor.fetchall()}
        
    # Group Varsha segments by video
    varsha_by_video = {}
    for s in varsha_segs:
        vid = s['video_id']
        seg_id = s['segment_id']
        if seg_id in embeddings:
            varsha_by_video.setdefault(vid, []).append(embeddings[seg_id])
            
    vids = sorted(list(varsha_by_video.keys()))
    random.seed(42) # For reproducibility
    random.shuffle(vids)
    
    split_idx = int(len(vids) * 0.7)
    train_vids = set(vids[:split_idx])
    test_vids = set(vids[split_idx:])
    
    print(f"Total reference videos: {len(vids)}")
    print(f"Train videos: {len(train_vids)}, Test videos: {len(test_vids)}")
    
    train_varsha_embs = [e for vid in train_vids for e in varsha_by_video[vid]]
    test_varsha_embs = [e for vid in test_vids for e in varsha_by_video[vid]]
    
    # Split instances into train/test based on video_id
    train_unknowns = []
    test_unknowns = []
    for inst in instances:
        inst_id = inst['speaker_instance_id']
        meta = instance_metadata.get(inst_id)
        if not meta: continue
        if meta['raw_label'] != 'Varsha Rekhate' and inst_id in embeddings:
            if meta['video_id'] in train_vids:
                train_unknowns.append(embeddings[inst_id])
            elif meta['video_id'] in test_vids:
                test_unknowns.append(embeddings[inst_id])
            else:
                # If video wasn't in the Varsha reference list, randomly assign
                if random.random() < 0.7:
                    train_unknowns.append(embeddings[inst_id])
                else:
                    test_unknowns.append(embeddings[inst_id])
                    
    # Generate Train Distributions (for Thresholds)
    train_centroid = np.mean(train_varsha_embs, axis=0) if train_varsha_embs else None
    
    positive_sims = []
    # Sample pairs across DIFFERENT videos in train
    for _ in range(5000):
        if len(train_vids) < 2: break
        v1, v2 = random.sample(list(train_vids), 2)
        if varsha_by_video[v1] and varsha_by_video[v2]:
            e1 = random.choice(varsha_by_video[v1])
            e2 = random.choice(varsha_by_video[v2])
            positive_sims.append(get_cosine_similarity(e1, e2))
            
    negative_sims = []
    if train_centroid is not None and train_unknowns:
        for _ in range(min(5000, len(train_unknowns))):
            e = random.choice(train_unknowns)
            negative_sims.append(get_cosine_similarity(e, train_centroid))
            
    # Calculate thresholds from Train Distribution
    pos_1st = np.percentile(positive_sims, 1) if positive_sims else 0.70
    pos_5th = np.percentile(positive_sims, 5) if positive_sims else 0.65
    
    threshold_high = round(float(max(pos_1st, 0.68)), 3)
    threshold_probable = round(float(max(pos_5th, 0.62)), 3)
    threshold_reject = 0.50
    
    # Evaluate on Test Split (Holdout Validation)
    tp, fp, fn, tn = 0, 0, 0, 0
    if train_centroid is not None:
        for e in test_varsha_embs:
            sim = get_cosine_similarity(e, train_centroid)
            if sim >= threshold_probable:
                tp += 1
            else:
                fn += 1
                
        for e in test_unknowns:
            sim = get_cosine_similarity(e, train_centroid)
            if sim >= threshold_probable:
                # We assume non-Varsha label means negative. (Some might actually be Varsha, so FPR will be slightly pessimistic)
                fp += 1
            else:
                tn += 1
                
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    config = {
        "speaker_model": "speechbrain/spkrec-ecapa-voxceleb",
        "audio_sample_rate": 16000,
        "similarity_metric": "cosine",
        "threshold_profile": "speaker_resolution_v2",
        "thresholds": {
            "CONFIRMED": threshold_high + 0.05, # Arbitrary super high band
            "HIGH_CONFIDENCE": threshold_high,
            "PROBABLE": threshold_probable,
            "AMBIGUOUS_LOWER_BOUND": threshold_reject
        }
    }
    
    with open(derived_dir / "speaker_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        
    # Calibration Report
    with open(reports_dir / "speaker_similarity_calibration.md", "w", encoding="utf-8") as f:
        f.write("# Speaker Similarity Calibration\n\n")
        f.write(f"- **Train Videos:** {len(train_vids)}\n")
        f.write(f"- **Positive Samples:** {len(positive_sims)}\n")
        f.write(f"- **Negative Samples:** {len(negative_sims)}\n\n")
        f.write("## Calibrated Thresholds\n\n")
        f.write(f"- **HIGH_CONFIDENCE:** `>= {threshold_high}`\n")
        f.write(f"- **PROBABLE:** `>= {threshold_probable}`\n")
        f.write(f"- **AMBIGUOUS:** Between `{threshold_reject}` and `{threshold_probable}`\n")
        f.write(f"- **REJECTED:** `< {threshold_reject}`\n\n")
        
    # Holdout Report
    with open(reports_dir / "varsha_holdout_validation.md", "w", encoding="utf-8") as f:
        f.write("# Varsha Holdout Validation\n\n")
        f.write("This validation evaluates the embedding centroid methodology and thresholds against unseen holdout videos.\n\n")
        f.write(f"- **Holdout Test Videos (Varsha References):** {len(test_vids)}\n")
        f.write(f"- **Holdout Varsha Audio Segments:** {len(test_varsha_embs)}\n")
        f.write(f"- **Holdout Non-Varsha Instances:** {len(test_unknowns)}\n\n")
        f.write("## Results\n\n")
        f.write(f"- **True Positives (TP):** {tp}\n")
        f.write(f"- **False Positives (FP):** {fp}\n")
        f.write(f"- **True Negatives (TN):** {tn}\n")
        f.write(f"- **False Negatives (FN):** {fn}\n\n")
        f.write("## Metrics\n\n")
        f.write(f"- **Precision:** {precision*100:.2f}%\n")
        f.write(f"- **Recall:** {recall*100:.2f}%\n")
        f.write(f"- **False Positive Rate (FPR):** {fpr*100:.2f}%\n\n")
        f.write("> **Note:** The FPR may be artificially inflated if some 'Unknown' instances in the test set are actually Varsha speaking, as we expect.\n")
        
    print("Calibration and Holdout Validation complete.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_calibration(args.base)
