import sqlite3
import json
from pathlib import Path
import os
import subprocess
import tempfile
import torch
import torchaudio
import soundfile as sf
import numpy as np
from tqdm import tqdm
from src.database import CorpusDatabase
from speechbrain.inference.speaker import EncoderClassifier

device = "cuda" if torch.cuda.is_available() else "cpu"

def extract_segment_audio(video_path: str, start: float, end: float, out_path: str):
    duration = end - start
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(start),
        "-i", video_path,
        "-t", str(duration),
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        out_path
    ]
    subprocess.run(cmd, check=True)

def compute_embedding(classifier: EncoderClassifier, wav_path: str) -> np.ndarray:
    data, fs = sf.read(wav_path)
    if len(data) == 0:
        return None
    signal = torch.tensor(data).float().unsqueeze(0).to(device)
    if fs != 16000:
        signal = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000).to(device)(signal)
    with torch.no_grad():
        emb = classifier.encode_batch(signal)
    return emb.squeeze().cpu().numpy()

def load_media_manifest(base_dir: Path):
    manifest_path = base_dir / "data" / "derived" / "media_manifest.jsonl"
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d["media_status"] == "FOUND":
                    manifest[d["video_id"]] = d["local_media_path"]
    return manifest

def run_embeddings(base_dir: Path):
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    
    derived_dir = base_dir / "data" / "derived"
    derived_dir.mkdir(exist_ok=True, parents=True)
    
    manifest = load_media_manifest(base_dir)
    if not manifest:
        print("Media manifest is empty or missing.")
        return
        
    print(f"Initializing SpeechBrain model on {device}...")
    classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
    
    with db.conn:
        cursor = db.conn.cursor()
        
        # Build High-Confidence Varsha Anchors (Phase 2)
        # Criteria: raw_label='Varsha Rekhate', duration >= 4.0, confidence >= 0.8
        cursor.execute('''
            SELECT segment_id, video_id, speaker_instance_id, start, end, quality_json, confidence
            FROM segments
            WHERE raw_label = 'Varsha Rekhate' 
              AND (end - start) >= 4.0
              AND confidence >= 0.8
        ''')
        varsha_cands = cursor.fetchall()
        
    high_conf_varsha = []
    # Filter out segments with OVERLAPPING_SEGMENT or UNICODE_REPLACEMENT flags
    for row in varsha_cands:
        q_json = json.loads(row['quality_json']) if row['quality_json'] else {}
        flags = q_json.get('flags', [])
        if "OVERLAPPING_SEGMENT" not in flags and "UNICODE_REPLACEMENT_CHARACTER" not in flags:
            high_conf_varsha.append({
                "video_id": row['video_id'],
                "segment_id": row['segment_id'],
                "speaker_instance_id": row['speaker_instance_id'],
                "start_time": row['start'],
                "end_time": row['end'],
                "reference_quality": "HIGH",
                "reason": ["Long duration", "High confidence", "No overlap"]
            })
            
    with open(derived_dir / "varsha_reference_segments.jsonl", "w", encoding="utf-8") as f:
        for v in high_conf_varsha:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
            
    print(f"Selected {len(high_conf_varsha)} high-confidence Varsha reference segments.")
    
    # Cache management (Phase 24)
    embeddings_cache_path = derived_dir / "speaker_embeddings.npz"
    manifest_cache_path = derived_dir / "speaker_embeddings_manifest.jsonl"
    
    embeddings = {}
    if embeddings_cache_path.exists():
        try:
            npz = np.load(embeddings_cache_path)
            embeddings = {k: npz[k] for k in npz.files}
        except Exception:
            pass
            
    cache_manifest = {}
    if manifest_cache_path.exists():
        with open(manifest_cache_path, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                cache_manifest[d['segment_id']] = d
                
    # Phase 6: Speaker-instance embeddings
    with db.conn:
        cursor.execute('''
            SELECT speaker_instance_id, video_id, raw_label
            FROM speaker_instances
        ''')
        instances = cursor.fetchall()
        
    instance_aggregates = []
    
    with tempfile.TemporaryDirectory() as tmpdir:
        for inst in tqdm(instances, desc="Computing instance embeddings"):
            inst_id = inst['speaker_instance_id']
            vid = inst['video_id']
            
            if vid not in manifest:
                continue
            video_path = manifest[vid]
            
            # Get up to 5 longest segments for this instance
            with db.conn:
                cursor.execute('''
                    SELECT segment_id, start, end 
                    FROM segments 
                    WHERE speaker_instance_id = ? AND (end - start) >= 2.0
                    ORDER BY (end - start) DESC
                    LIMIT 5
                ''', (inst_id,))
                segs = cursor.fetchall()
                
            if not segs:
                continue
                
            inst_embs = []
            usable_seconds = 0.0
            
            for row in segs:
                seg_id = row['segment_id']
                duration = row['end'] - row['start']
                
                if seg_id in embeddings:
                    inst_embs.append(embeddings[seg_id])
                    usable_seconds += duration
                else:
                    wav_path = os.path.join(tmpdir, f"{seg_id}.wav")
                    try:
                        extract_segment_audio(video_path, row['start'], row['end'], wav_path)
                        emb = compute_embedding(classifier, wav_path)
                        if emb is not None:
                            embeddings[seg_id] = emb
                            inst_embs.append(emb)
                            usable_seconds += duration
                            cache_manifest[seg_id] = {
                                "segment_id": seg_id,
                                "video_id": vid,
                                "speaker_model": "speechbrain/spkrec-ecapa-voxceleb",
                                "audio_sample_rate": 16000
                            }
                    except Exception as e:
                        pass
                        
            if inst_embs:
                centroid = np.mean(inst_embs, axis=0)
                # Store centroid in embeddings with inst_id key
                embeddings[inst_id] = centroid
                
                instance_aggregates.append({
                    "speaker_instance_id": inst_id,
                    "usable_audio_seconds": round(usable_seconds, 2),
                    "embedding_sample_count": len(inst_embs),
                    "quality": "GOOD" if usable_seconds >= 10.0 else ("FAIR" if usable_seconds >= 4.0 else "POOR")
                })
                
    # Save cache
    np.savez(embeddings_cache_path, **embeddings)
    with open(manifest_cache_path, "w", encoding="utf-8") as f:
        for v in cache_manifest.values():
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
            
    inst_manifest_path = derived_dir / "speaker_instance_embeddings_manifest.jsonl"
    with open(inst_manifest_path, "w", encoding="utf-8") as f:
        for i in instance_aggregates:
            f.write(json.dumps(i, ensure_ascii=False) + "\n")
            
    print(f"\nEmbedded {len(instance_aggregates)} speaker instances.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_embeddings(args.base)
