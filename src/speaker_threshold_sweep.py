import json
from pathlib import Path
import numpy as np

def get_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

def run_threshold_sweep(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    val_dir = derived_dir / "validation"
    reports_dir = base_dir / "reports"
    
    # Load Embeddings Cache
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
    
    # Load Validation Sets
    positives = []
    with open(val_dir / "varsha_positive_instances_v3.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            positives.append(json.loads(line))
            
    negatives = []
    with open(val_dir / "varsha_negative_instances_v3.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            negatives.append(json.loads(line))
            
    pos_sims = []
    for p in positives:
        iid = p['speaker_instance_id']
        if iid in embeddings:
            pos_sims.append(get_cosine_similarity(embeddings[iid], global_centroid))
            
    neg_sims = []
    for n in negatives:
        iid = n['speaker_instance_id']
        if iid in embeddings:
            neg_sims.append(get_cosine_similarity(embeddings[iid], global_centroid))
            
    # Sweep Thresholds
    thresholds = [x/100.0 for x in range(60, 91, 1)] + [x/1000.0 for x in range(715, 785, 5)]
    thresholds = sorted(list(set(thresholds)))
    results = []
    
    for t in thresholds:
        tp = sum(1 for s in pos_sims if s >= t)
        fn = sum(1 for s in pos_sims if s < t)
        fp = sum(1 for s in neg_sims if s >= t)
        tn = sum(1 for s in neg_sims if s < t)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Wilson Score Interval for Precision
        n_pred_pos = tp + fp
        if n_pred_pos > 0:
            z = 1.96
            denominator = 1 + z**2/n_pred_pos
            centre_adjusted_probability = precision + z**2 / (2*n_pred_pos)
            adjusted_standard_deviation = np.sqrt((precision*(1 - precision) + z**2 / (4*n_pred_pos)) / n_pred_pos)
            lower_bound = (centre_adjusted_probability - z*adjusted_standard_deviation) / denominator
        else:
            lower_bound = 0.0
            
        results.append({
            "threshold": t,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "precision_lb": lower_bound, "recall": recall, "fpr": fpr,
            "specificity": specificity, "fnr": fnr, "f1": f1
        })
        
    # Write CSV
    with open(reports_dir / "varsha_threshold_sweep_v3.csv", "w", encoding="utf-8") as f:
        f.write("Threshold,Precision,Precision_LB,Recall,FPR,FNR,Specificity,F1,TP,FP,TN,FN\n")
        for r in results:
            f.write(f"{r['threshold']:.3f},{r['precision']:.4f},{r['precision_lb']:.4f},{r['recall']:.4f},{r['fpr']:.4f},{r['fnr']:.4f},{r['specificity']:.4f},{r['f1']:.4f},{r['tp']},{r['fp']},{r['tn']},{r['fn']}\n")
            
    # Write MD
    with open(reports_dir / "varsha_threshold_sweep_v3.md", "w", encoding="utf-8") as f:
        f.write("# Varsha Threshold Sweep V3\n\n")
        f.write("| Threshold | Precision | Prec LB 95% | Recall | FPR | FNR | Specificity | F1 | TP | FP | TN | FN |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['threshold']:.3f} | {r['precision']:.3f} | {r['precision_lb']:.3f} | {r['recall']:.3f} | {r['fpr']:.3f} | {r['fnr']:.3f} | {r['specificity']:.3f} | {r['f1']:.3f} | {r['tp']} | {r['fp']} | {r['tn']} | {r['fn']} |\n")
            
    # Select AUTO Threshold (Target >= 99% Precision)
    auto_threshold = 0.85 # Fail-safe high
    review_threshold = 0.60 # Fail-safe low
    
    # We want a very safe threshold: the highest threshold that maintains >= 99% precision AND >= 90% recall
    valid_autos = [r for r in results if r['precision'] >= 0.99 and r['recall'] >= 0.90]
    if valid_autos:
        auto_threshold = max(r['threshold'] for r in valid_autos)
    else:
        # Fallback to the one with highest F1 that has >=99% precision
        valid_autos = [r for r in results if r['precision'] >= 0.99]
        if valid_autos:
            auto_threshold = min(r['threshold'] for r in valid_autos) # lowest that gives 99%
        else:
            auto_threshold = 0.85
            
    # Review threshold is something lower that captures borderline cases. 
    # Let's set it to the lowest threshold that gives >= 90% precision, or auto_threshold - 0.05
    valid_reviews = [r for r in results if r['precision'] >= 0.90]
    if valid_reviews:
        review_threshold = min(r['threshold'] for r in valid_reviews)
        # Ensure there's a gap
        review_threshold = min(review_threshold, auto_threshold - 0.05)
    else:
        review_threshold = auto_threshold - 0.05
        
    if review_threshold < 0.60: review_threshold = 0.60
    
    config = {
        "speaker_model": "speechbrain/spkrec-ecapa-voxceleb",
        "audio_sample_rate": 16000,
        "similarity_metric": "cosine",
        "threshold_profile": "varsha_precision_v3",
        "thresholds": {
            "SAFE_AUTO_ATTRIBUTION": round(auto_threshold, 3),
            "REVIEW_REQUIRED": round(review_threshold, 3)
        }
    }
    
    with open(derived_dir / "speaker_thresholds_v3.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        
    # Precision Calibration V3 Report
    with open(reports_dir / "varsha_precision_calibration_v3.md", "w", encoding="utf-8") as f:
        f.write("# Varsha Precision Calibration V3\n\n")
        f.write(f"- **AUTO Threshold:** `>= {auto_threshold:.3f}`\n")
        f.write(f"- **REVIEW Threshold:** `>= {review_threshold:.3f}` and `< {auto_threshold:.3f}`\n")
        f.write(f"- **REJECTED:** `< {review_threshold:.3f}`\n\n")
        
        auto_res = next(r for r in results if r['threshold'] == auto_threshold)
        f.write("## Auto Tier Projected Metrics\n")
        f.write(f"- Precision: {auto_res['precision']*100:.2f}% (95% CI Lower Bound: {auto_res['precision_lb']*100:.2f}%)\n")
        f.write(f"- Recall: {auto_res['recall']*100:.2f}%\n")
        f.write(f"- FPR: {auto_res['fpr']*100:.2f}%\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_threshold_sweep(args.base)
