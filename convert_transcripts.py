import json
from pathlib import Path
import re

raw_dir = Path(r"X:\ytdl\varsharekhate24\knowledge\transcripts\raw")
out_dir = Path(r"X:\ytdl\varsharekhate24\knowledge\transcripts\paragraphs")
out_dir.mkdir(parents=True, exist_ok=True)

count = 0
for json_file in raw_dir.glob("*.json"):
    with json_file.open("r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except Exception as e:
            print(f"Error parsing {json_file}: {e}")
            continue
    
    segments = data.get("segments", [])
    if not segments:
        continue
        
    paragraphs = []
    current_paragraph = []
    
    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
            
        current_paragraph.append(text)
        
        # Simple heuristic to break paragraphs: every ~5-8 sentences, or if there's a long pause
        # but since we don't look at pauses here, let's just break every 8 segments.
        if len(current_paragraph) >= 8 and text.endswith(('.', '?', '!')):
            paragraphs.append(" ".join(current_paragraph))
            current_paragraph = []
            
    if current_paragraph:
        paragraphs.append(" ".join(current_paragraph))
        
    final_text = "\n\n".join(paragraphs)
    
    out_file = out_dir / (json_file.stem + ".txt")
    out_file.write_text(final_text, encoding="utf-8")
    count += 1

print(f"Successfully converted {count} transcripts to paragraph format.")
print(f"Saved to: {out_dir}")
