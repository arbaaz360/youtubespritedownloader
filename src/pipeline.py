import json
from pathlib import Path
import sys
import sqlite3
from src.database import CorpusDatabase

def validate_speakers(base_dir: Path):
    derived_dir = base_dir / "data" / "derived"
    canonical_dir = base_dir / "data" / "canonical"
    
    # 1. Total Source Instances
    db = CorpusDatabase(base_dir / "data" / "vlog_corpus.sqlite")
    with db.conn:
        cursor = db.conn.cursor()
        cursor.execute("SELECT speaker_instance_id FROM speaker_instances")
        source_instances = {r['speaker_instance_id'] for r in cursor.fetchall()}
        
    num_source = len(source_instances)
    
    # 2. Resolution Records
    resolutions = []
    res_path = derived_dir / "speaker_identity_resolutions_v3.jsonl"
    if not res_path.exists():
        print(f"Error: {res_path} does not exist.")
        sys.exit(1)
        
    with open(res_path, "r", encoding="utf-8") as f:
        for line in f:
            resolutions.append(json.loads(line))
            
    resolved_instances = {r['speaker_instance_id'] for r in resolutions}
    
    num_resolved = len(resolutions)
    num_missing = len(source_instances - resolved_instances)
    
    # 3. Check Embeddings
    embedding_manifest = derived_dir / "speaker_instance_embeddings_manifest.jsonl"
    emb_count = sum(1 for _ in open(embedding_manifest, "r", encoding="utf-8")) if embedding_manifest.exists() else 0
    no_usable_audio = num_source - emb_count
    
    # 4. Check references
    ref_manifest = derived_dir / "varsha_reference_segments.jsonl"
    ref_count = sum(1 for _ in open(ref_manifest, "r", encoding="utf-8")) if ref_manifest.exists() else 0
    
    # 5. Holdout Report check
    holdout_report = base_dir / "reports" / "varsha_precision_calibration_v3.md"
    has_holdout = holdout_report.exists()
    
    # 5b. Leakage check
    audit_report = base_dir / "reports" / "validation_ground_truth_audit_v3.md"
    leakage = -1
    if audit_report.exists():
        content = open(audit_report, "r", encoding="utf-8").read()
        if "leakage:** 0" in content:
            leakage = 0
    
    # 6. Check canonical persons
    persons_path = canonical_dir / "persons.jsonl"
    valid_person_ids = set()
    if persons_path.exists():
        with open(persons_path, "r", encoding="utf-8") as f:
            for line in f:
                valid_person_ids.add(json.loads(line)['person_id'])
                
    invalid_person_refs = 0
    for r in resolutions:
        pid = r.get('canonical_person_id')
        if pid is not None and pid not in valid_person_ids:
            invalid_person_refs += 1
            
    print(f"Speaker instances                        {num_source}")
    print(f"Resolution records                       {num_resolved}")
    print(f"Missing resolution records                 {num_missing}\n")
    print(f"Embedding-backed instances               {emb_count}")
    print(f"Instances lacking usable audio           {no_usable_audio}\n")
    print(f"Varsha reference clips                   {ref_count}")
    print(f"Varsha precision calibrated              Evaluated: {has_holdout}")
    print(f"Reference/validation leakage             {leakage}\n")
    print(f"Invalid canonical-person references        {invalid_person_refs}")
    
    policy_path = base_dir / "config" / "knowledge_speaker_policy.json"
    has_policy = policy_path.exists()
    
    if num_missing == 0 and invalid_person_refs == 0 and emb_count > 0 and has_holdout and leakage == 0 and has_policy:
        print("\nREADY FOR KNOWLEDGE EXTRACTION")
    else:
        print("\nNOT READY FOR KNOWLEDGE EXTRACTION")
        if leakage != 0:
            print("-> FAIL: Validation leakage is not 0 or audit report missing.")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["speakers"])
    parser.add_argument("action", choices=["validate"])
    parser.add_argument("--base", type=Path, default=Path("."))
    
    args = parser.parse_args()
    
    if args.command == "speakers" and args.action == "validate":
        validate_speakers(args.base)
