import pytest
from src.schema import Segment, SpeakerInfo, TextData, SourceInfo, QualityInfo, LanguageData
from src.diarization_analysis import analyze_diarization

def test_utterance_end_time_and_monotonicity():
    # Unsorted segments that overlap intentionally
    seg1 = Segment(
        segment_id="1", video_id="v1", start=1.0, end=2.0, 
        speaker=SpeakerInfo(raw_label="Speaker A", speaker_instance_id="instA"),
        text=TextData(raw="Hello"), source=SourceInfo(transcript_file="f", segment_index=1)
    )
    seg2 = Segment(
        segment_id="2", video_id="v1", start=3.0, end=5.0, 
        speaker=SpeakerInfo(raw_label="Speaker A", speaker_instance_id="instA"),
        text=TextData(raw="World"), source=SourceInfo(transcript_file="f", segment_index=2)
    )
    seg_out_of_order = Segment(
        segment_id="3", video_id="v1", start=2.5, end=3.5, 
        speaker=SpeakerInfo(raw_label="Speaker A", speaker_instance_id="instA"),
        text=TextData(raw="Middle"), source=SourceInfo(transcript_file="f", segment_index=3)
    )
    
    # Passed in raw order
    utts, _, _ = analyze_diarization([seg1, seg2, seg_out_of_order])
    
    assert len(utts) > 0
    # End time should be max of all constituent segments
    utt = utts[0]
    assert utt.start == 1.0
    assert utt.end == 5.0
    
    # The segment should have been flagged for order anomaly because 2.5 comes after 3.0 in array
    # But diarization_analysis sorts it before processing.
    assert any("NON_MONOTONIC" in f.value for f in seg_out_of_order.quality.flags)
    
def test_raw_speaker_label_preservation():
    seg1 = Segment(
        segment_id="1", video_id="v1", start=1.0, end=2.0, 
        speaker=SpeakerInfo(raw_label="Speaker 17", speaker_instance_id="inst17"),
        text=TextData(raw="Hello"), source=SourceInfo(transcript_file="f", segment_index=1)
    )
    utts, _, _ = analyze_diarization([seg1])
    assert seg1.speaker.raw_label == "Speaker 17"

def test_raw_text_preservation():
    raw_text = "This is some raw text \ufffd with missing bytes."
    seg1 = Segment(
        segment_id="1", video_id="v1", start=1.0, end=2.0, 
        speaker=SpeakerInfo(raw_label="A", speaker_instance_id="A"),
        text=TextData(raw=raw_text),
        source=SourceInfo(transcript_file="f", segment_index=1)
    )
    utts, _, _ = analyze_diarization([seg1])
    assert seg1.text.raw == raw_text
