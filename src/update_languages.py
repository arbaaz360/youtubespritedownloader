"""Re-run script detection on segments with empty scripts[] and update the DB."""
import json, sys
from pathlib import Path
from src.database import CorpusDatabase
from src.normalization import normalize_and_analyze_text

sys.stdout.reconfigure(encoding='utf-8')

def run(base_dir: Path):
    db_path = base_dir / "data" / "vlog_corpus.sqlite"
    db = CorpusDatabase(db_path)
    cursor = db.conn.cursor()
    
    # Find segments with empty or missing scripts
    cursor.execute("SELECT segment_id, text_raw, language_json FROM segments")
    rows = cursor.fetchall()
    
    updated = 0
    for row in rows:
        lang_data = json.loads(row['language_json']) if row['language_json'] else {}
        scripts = lang_data.get('scripts', [])
        
        # Re-run normalization to get updated language data
        _, new_lang, _ = normalize_and_analyze_text(row['text_raw'] or "")
        new_lang_dict = new_lang.model_dump()
        
        # Only update if we found new scripts
        if new_lang_dict['scripts'] != scripts:
            cursor.execute(
                "UPDATE segments SET language_json = ? WHERE segment_id = ?",
                (json.dumps(new_lang_dict), row['segment_id'])
            )
            updated += 1
    
    db.conn.commit()
    print(f"Updated language data for {updated} segments.")
    
    # Verify
    cursor.execute("SELECT COUNT(*) FROM segments WHERE language_json LIKE '%\"scripts\": []%' OR language_json LIKE '%\"scripts\":[]%'")
    remaining = cursor.fetchone()[0]
    print(f"Segments still with empty scripts[]: {remaining}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("."))
    args = parser.parse_args()
    run(args.base)
