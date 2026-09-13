from typing import List, Tuple
import hashlib
from src.schema import Segment, Utterance, SpeakerIdentityCandidate, QualityFlagType, ProcessingChunk

def generate_deterministic_id(*args) -> str:
    h = hashlib.sha256()
    for arg in args:
        h.update(str(arg).encode('utf-8'))
    return h.hexdigest()[:16]

def analyze_diarization(segments: List[Segment]) -> Tuple[List[Utterance], List[SpeakerIdentityCandidate], List[ProcessingChunk]]:
    utterances = []
    candidates = []
    chunks = []
    
    if not segments:
        return [], [], []
        
    # Sort segments by start, end, source_index
    # First check for non-monotonic timestamps
    for i in range(1, len(segments)):
        prev = segments[i-1]
        curr = segments[i]
        if prev.start is not None and curr.start is not None and prev.start > curr.start:
            curr.quality.flags.append(QualityFlagType.NON_MONOTONIC_SOURCE_TIMESTAMPS)
            curr.quality.flags.append(QualityFlagType.SEGMENT_ORDER_ANOMALY)
            
    segments.sort(key=lambda s: (s.start or 0.0, s.end or 0.0, s.source.segment_index))
        
    # 1. Flag A -> UNKNOWN -> A patterns
    for i in range(1, len(segments) - 1):
        prev_seg = segments[i-1]
        curr_seg = segments[i]
        next_seg = segments[i+1]
        
        is_unknown = 'unknown' in curr_seg.speaker.raw_label.lower()
        if is_unknown and prev_seg.speaker.raw_label == next_seg.speaker.raw_label:
            if curr_seg.start is not None and prev_seg.end is not None:
                gap = curr_seg.start - prev_seg.end
                if gap < 0.5:
                    cand = SpeakerIdentityCandidate(
                        video_id=curr_seg.video_id,
                        segment_id=curr_seg.segment_id,
                        original=curr_seg.speaker.raw_label,
                        proposed=prev_seg.speaker.raw_label,
                        confidence=0.9,
                        reason=[
                            "same speaker before and after",
                            f"sub-second gap ({gap:.2f}s)"
                        ]
                    )
                    candidates.append(cand)
                    curr_seg.quality.flags.append(QualityFlagType.POSSIBLE_SPEAKER_FRAGMENTATION)

    # 2. Merge into Utterances (Conservative)
    current_utterance_segs = []
    
    def flush_utterance():
        if not current_utterance_segs:
            return
            
        first_seg = current_utterance_segs[0]
        
        joined_raw = " ".join(s.text.raw for s in current_utterance_segs)
        joined_norm = " ".join(s.text.normalized for s in current_utterance_segs if s.text.normalized)
        
        utt_start = min((s.start for s in current_utterance_segs if s.start is not None), default=None)
        utt_end = max((s.end for s in current_utterance_segs if s.end is not None), default=None)
        
        utt_id = generate_deterministic_id(first_seg.video_id, utt_start, first_seg.speaker.raw_label, "utterance")
        
        utt = Utterance(
            utterance_id=utt_id,
            source_segment_ids=[s.segment_id for s in current_utterance_segs],
            video_id=first_seg.video_id,
            start=utt_start,
            end=utt_end,
            speaker_instance_id=first_seg.speaker.speaker_instance_id,
            text_raw_joined=joined_raw,
            text_normalized_joined=joined_norm
        )
        utterances.append(utt)
        
        # Create processing chunks (approx 30s max)
        chunk_segs = []
        chunk_start = None
        for s in current_utterance_segs:
            if chunk_start is None:
                chunk_start = s.start
            chunk_segs.append(s)
            
            if s.end is not None and chunk_start is not None and (s.end - chunk_start >= 30.0):
                flush_chunk(utt, chunk_segs)
                chunk_segs = []
                chunk_start = None
                
        if chunk_segs:
            flush_chunk(utt, chunk_segs)
            
        current_utterance_segs.clear()

    def flush_chunk(utt: Utterance, c_segs: List[Segment]):
        c_start = min((s.start for s in c_segs if s.start is not None), default=0.0)
        c_end = max((s.end for s in c_segs if s.end is not None), default=0.0)
        c_text = " ".join(s.text.raw for s in c_segs)
        chunk_id = generate_deterministic_id(utt.utterance_id, c_start, "chunk")
        chunks.append(ProcessingChunk(
            chunk_id=chunk_id,
            utterance_id=utt.utterance_id,
            speaker_instance_id=utt.speaker_instance_id,
            start_time=c_start,
            end_time=c_end,
            source_segment_ids=[s.segment_id for s in c_segs],
            text=c_text
        ))

    for seg in segments:
        if 'unknown' in seg.speaker.raw_label.lower():
            seg.quality.flags.append(QualityFlagType.UNKNOWN_SPEAKER)
            
        if not current_utterance_segs:
            current_utterance_segs.append(seg)
        else:
            # Conservative merge: 
            # 1. same speaker
            # 2. gap < 2.0s
            last_seg = current_utterance_segs[-1]
            same_speaker = seg.speaker.raw_label == last_seg.speaker.raw_label
            
            gap = 0.0
            if seg.start is not None and last_seg.end is not None:
                gap = seg.start - last_seg.end
                
            if same_speaker and gap < 2.0 and gap >= -0.5: # Allow slight overlap
                current_utterance_segs.append(seg)
            else:
                flush_utterance()
                current_utterance_segs.append(seg)
                
    flush_utterance()
    
    return utterances, candidates, chunks
