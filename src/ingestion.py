import hashlib
import re
import json
from pathlib import Path
from typing import List, Tuple, Dict
from src.schema import Segment, SpeakerInfo, TextData, SourceInfo, QualityInfo, QualityFlagType, LanguageData

timestamp_pattern = re.compile(r'^\[(\d{2}:\d{2})\]\s+(.*?):$')

def generate_deterministic_id(*args) -> str:
    h = hashlib.sha256()
    for arg in args:
        h.update(str(arg).encode('utf-8'))
    return h.hexdigest()[:16]

def parse_time(time_str: str) -> float:
    # converts MM:SS to seconds
    parts = time_str.split(':')
    if len(parts) == 2:
        return float(parts[0]) * 60 + float(parts[1])
    return 0.0

def load_global_speakers_from_txt(txt_path: Path) -> Dict[float, str]:
    """Maps paragraph start times to global speaker labels."""
    mapping = {}
    if not txt_path.exists():
        return mapping
        
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            m = timestamp_pattern.match(line)
            if m:
                time_secs = parse_time(m.group(1))
                speaker_label = m.group(2).strip()
                mapping[time_secs] = speaker_label
    return mapping

def ingest_triangulated_transcript(video_id: str, raw_json_path: Path, temp_json_path: Path, txt_path: Path) -> List[Segment]:
    segments = []
    
    if not raw_json_path.exists() or not temp_json_path.exists():
        return segments
        
    with open(raw_json_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
        
    with open(temp_json_path, 'r', encoding='utf-8') as f:
        temp_data = json.load(f)
        
    txt_mapping = load_global_speakers_from_txt(txt_path)
    
    # The segments in raw_data["segments"] and temp_data should be 1-to-1
    raw_segments = raw_data.get("segments", [])
    
    # We need to map local_speaker (e.g. SPEAKER_01) to global_speaker (e.g. Varsha Rekhate)
    # We do this by seeing if any segment of this local_speaker exactly matches a start time in txt_mapping.
    local_to_global = {}
    for i in range(min(len(raw_segments), len(temp_data))):
        r_seg = raw_segments[i]
        t_seg = temp_data[i]
        
        # txt_mapping has exact seconds based on MM:SS, so we must round to nearest int to compare
        t_start_int = int(r_seg.get("start", 0.0))
        
        # We check within +/- 1 second because MM:SS rounds down usually.
        matched_global = None
        for offset in [0, -1, 1, -2, 2]:
            if float(t_start_int + offset) in txt_mapping:
                matched_global = txt_mapping[float(t_start_int + offset)]
                break
                
        if matched_global:
            local_to_global[t_seg.get("speaker", "UNKNOWN")] = matched_global

    primary_lang = raw_data.get("language", "unknown")
            
    for i in range(min(len(raw_segments), len(temp_data))):
        r_seg = raw_segments[i]
        t_seg = temp_data[i]
        
        start_time = r_seg.get("start")
        end_time = r_seg.get("end")
        raw_text = r_seg.get("text", "").strip()
        local_speaker = t_seg.get("speaker", "UNKNOWN")
        
        # Resolve global speaker
        global_speaker = local_to_global.get(local_speaker, local_speaker)
        if "unknown" in global_speaker.lower() and local_speaker != "UNKNOWN":
            global_speaker = f"Unknown ({local_speaker})"
            
        # Compute confidence from word probabilities
        confidence = None
        words = r_seg.get("words", [])
        if words:
            probs = [w.get("probability", 0.0) for w in words if "probability" in w]
            if probs:
                confidence = sum(probs) / len(probs)
        
        flags = []
        if not raw_text:
            flags.append(QualityFlagType.EMPTY_TEXT)
        if start_time is None or end_time is None:
            flags.append(QualityFlagType.INVALID_TIMESTAMP)
        if confidence is not None and confidence < 0.6:
            flags.append(QualityFlagType.LOW_CONFIDENCE)
            
        segment_id = generate_deterministic_id(video_id, start_time, end_time, i)
        speaker_instance_id = generate_deterministic_id(video_id, global_speaker)
        
        seg = Segment(
            segment_id=segment_id,
            video_id=video_id,
            start=start_time,
            end=end_time,
            speaker=SpeakerInfo(
                raw_label=global_speaker,
                speaker_instance_id=speaker_instance_id
            ),
            text=TextData(
                raw=raw_text,
                normalized=None
            ),
            source=SourceInfo(
                transcript_file=raw_json_path.name,
                segment_index=i
            ),
            language=LanguageData(
                primary=primary_lang,
                detected=[]
            ),
            quality=QualityInfo(flags=flags, confidence=confidence)
        )
        segments.append(seg)
        
    return segments
