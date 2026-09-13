import json
import logging
from pathlib import Path
from faster_whisper import WhisperModel

from .config import cfg

logger = logging.getLogger(__name__)

# Lazy initialization of the model
_model = None

def get_model() -> WhisperModel:
    global _model
    if _model is None:
        logger.info(f"Loading faster-whisper model: {cfg.transcription.model_size} on {cfg.transcription.device} ({cfg.transcription.compute_type})")
        _model = WhisperModel(
            cfg.transcription.model_size,
            device=cfg.transcription.device,
            compute_type=cfg.transcription.compute_type
        )
    return _model

def transcribe_audio(audio_filepath: Path, video_id: str) -> dict | None:
    """
    Transcribes audio using faster-whisper and saves raw JSON output.
    Returns the parsed JSON dictionary, or None if failed.
    """
    out_dir = cfg.paths.workspace / "transcripts" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{video_id}.json"
    
    if out_json.exists():
        logger.info(f"Transcript already exists for {video_id}")
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)
            
    logger.info(f"Transcribing {video_id}...")
    model = get_model()
    
    try:
        segments, info = model.transcribe(
            str(audio_filepath),
            language=cfg.transcription.language,
            word_timestamps=True,
            condition_on_previous_text=False # Usually better for vlog robustness
        )
        
        logger.info(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")
        
        transcript_data = {
            "video_id": video_id,
            "language": info.language,
            "language_probability": info.language_probability,
            "segments": []
        }
        
        for segment in segments:
            seg_dict = {
                "id": segment.id,
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": []
            }
            if segment.words:
                for word in segment.words:
                    seg_dict["words"].append({
                        "start": word.start,
                        "end": word.end,
                        "word": word.word,
                        "probability": word.probability
                    })
            transcript_data["segments"].append(seg_dict)
            
        # Save raw output
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(transcript_data, f, ensure_ascii=False, indent=2)
            
        logger.info(f"Successfully transcribed {video_id} ({len(transcript_data['segments'])} segments)")
        return transcript_data
        
    except Exception as e:
        logger.error(f"Transcription failed for {video_id}: {e}")
        return None
