import sqlite3
import subprocess
import tempfile
import os
from pathlib import Path
import torch
import torchaudio
import soundfile as sf
import numpy as np
from tqdm import tqdm
from src.database import CorpusDatabase
from speechbrain.inference.speaker import EncoderClassifier

# Device configuration
device = "cuda" if torch.cuda.is_available() else "cpu"

# Globals
VIDEOS_DIR = Path("X:/ytdl/varsharekhate24/videos")

def get_video_path(video_id: str) -> Path:
    for p in VIDEOS_DIR.glob(f"*{video_id}*.mp4"):
        return p
    return None

def extract_segment_audio(video_path: Path, start: float, end: float, out_path: Path):
    duration = end - start
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", str(start),
        "-i", str(video_path),
        "-t", str(duration),
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
        str(out_path)
    ]
    subprocess.run(cmd, check=True)

def compute_embedding(classifier: EncoderClassifier, wav_path: Path) -> np.ndarray:
    data, fs = sf.read(str(wav_path))
    signal = torch.tensor(data).float().unsqueeze(0).to(device)
    if fs != 16000:
        signal = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000).to(device)(signal)
    with torch.no_grad():
        emb = classifier.encode_batch(signal)
    return emb.squeeze().cpu().numpy()

def get_cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

def run_resolution(base_dir: Path):
    print(f"Initializing SpeechBrain model on {device}...")
    classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
    
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    
    # 1. Compute Varsha Centroid
    print("\n--- Computing Varsha Centroid ---")
    with db.conn:
        cursor = db.conn.cursor()
        # Get top 50 longest Varsha segments
        cursor.execute('''
            SELECT s.segment_id, s.video_id, s.start, s.end 
            FROM segments s
            JOIN speaker_instances i ON s.speaker_instance_id = i.speaker_instance_id
            WHERE i.canonical_person_id = 'person_varsha_rekhate'
            ORDER BY (s.end - s.start) DESC
            LIMIT 50
        ''')
        varsha_segs = cursor.fetchall()
        
    varsha_embs = []
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        for row in tqdm(varsha_segs, desc="Extracting Varsha embeddings"):
            vid = row['video_id']
            vp = get_video_path(vid)
            if not vp:
                continue
            wav_path = tmpdir_path / f"{row['segment_id']}.wav"
            try:
                extract_segment_audio(vp, row['start'], row['end'], wav_path)
                emb = compute_embedding(classifier, wav_path)
                varsha_embs.append(emb)
            except Exception as e:
                print(f"Failed to process {vid}: {e}")
                
    if not varsha_embs:
        print("No valid Varsha segments found to build centroid.")
        return
        
    varsha_centroid = np.mean(varsha_embs, axis=0)
    print(f"Computed Varsha centroid from {len(varsha_embs)} segments.")
    
    # 2. Process Candidates
    print("\n--- Processing Candidate Speakers ---")
    with db.conn:
        cursor.execute('''
            SELECT speaker_instance_id, video_id, raw_label
            FROM speaker_instances
            WHERE canonical_person_id IS NULL OR canonical_person_id != 'person_varsha_rekhate'
        ''')
        candidates = cursor.fetchall()
        
    resolved_count = 0
    threshold = 0.65 # Safe threshold for ECAPA-TDNN
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        for cand in tqdm(candidates, desc="Resolving candidates"):
            instance_id = cand['speaker_instance_id']
            vid = cand['video_id']
            raw_label = cand['raw_label']
            
            vp = get_video_path(vid)
            if not vp:
                continue
                
            # Get top 3 longest segments for this speaker
            with db.conn:
                cursor.execute('''
                    SELECT segment_id, start, end 
                    FROM segments 
                    WHERE speaker_instance_id = ?
                    ORDER BY (end - start) DESC
                    LIMIT 3
                ''', (instance_id,))
                segs = cursor.fetchall()
                
            cand_embs = []
            for row in segs:
                if row['end'] - row['start'] < 1.0: # Skip very short segments
                    continue
                wav_path = tmpdir_path / f"{row['segment_id']}.wav"
                try:
                    extract_segment_audio(vp, row['start'], row['end'], wav_path)
                    emb = compute_embedding(classifier, wav_path)
                    cand_embs.append(emb)
                except Exception:
                    pass
                    
            if cand_embs:
                cand_centroid = np.mean(cand_embs, axis=0)
                sim = get_cosine_similarity(varsha_centroid, cand_centroid)
                if sim > threshold:
                    resolved_count += 1
                    # Update database
                    with db.conn:
                        cursor.execute('''
                            UPDATE speaker_instances 
                            SET canonical_person_id = 'person_varsha_rekhate' 
                            WHERE speaker_instance_id = ?
                        ''', (instance_id,))
                        # Keep segments raw_label as is (immutable) but the instance points to Varsha now.
            
    print(f"\nResolved {resolved_count} unknown speaker instances to Varsha Rekhate.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run_resolution(args.base)
