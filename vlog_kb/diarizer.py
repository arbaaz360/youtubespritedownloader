import os
import logging
from pathlib import Path

from pyannote.audio import Pipeline
import torch

from .config import cfg

logger = logging.getLogger(__name__)

# Lazy load the pipeline
_pipeline = None

def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        token = os.environ.get("HUGGINGFACE_ACCESS_TOKEN")
        if not token:
            raise ValueError("HUGGINGFACE_ACCESS_TOKEN environment variable must be set for pyannote.audio.")
            
        logger.info(f"Loading diarization pipeline: {cfg.diarization.model}")
        try:
            _pipeline = Pipeline.from_pretrained(
                cfg.diarization.model,
                token=token
            )
            # Move to GPU if available
            _pipeline.to(torch.device("cuda"))
            logger.info("Diarization pipeline loaded on CUDA.")
        except Exception as e:
            logger.error(f"Failed to load pyannote pipeline: {e}")
            raise
            
    return _pipeline

def diarize_audio(audio_filepath: Path, video_id: str) -> list[dict] | None:
    """
    Performs speaker diarization on the audio file.
    Returns a list of dictionaries with 'start', 'end', and 'speaker_local'.
    """
    try:
        pipeline = get_pipeline()
        logger.info(f"Diarizing {video_id}...")
        
        import soundfile as sf
        import torch
        waveform, sample_rate = sf.read(str(audio_filepath))
        waveform = torch.from_numpy(waveform).float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        else:
            waveform = waveform.t()
        # This returns an Annotation object
        diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})
        
        if hasattr(diarization, "speaker_diarization"):
            diarization = diarization.speaker_diarization

        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker_local": speaker
            })
            
        logger.info(f"Diarization complete for {video_id}: found {len(set([s['speaker_local'] for s in segments]))} speakers.")
        return segments
    except Exception as e:
        logger.error(f"Diarization failed for {video_id}: {e}", exc_info=True)
        return None
