from typing import List, Optional, Dict
from pydantic import BaseModel, Field
from enum import Enum

class QualityFlagType(str, Enum):
    EMPTY_TEXT = "EMPTY_TEXT"
    INVALID_TIMESTAMP = "INVALID_TIMESTAMP"
    OVERLAPPING_SEGMENT = "OVERLAPPING_SEGMENT"
    ZERO_DURATION_SEGMENT = "ZERO_DURATION_SEGMENT"
    VERY_SHORT_SEGMENT = "VERY_SHORT_SEGMENT"
    VERY_LONG_SEGMENT = "VERY_LONG_SEGMENT"
    UNKNOWN_SPEAKER = "UNKNOWN_SPEAKER"
    POSSIBLE_SPEAKER_FRAGMENTATION = "POSSIBLE_SPEAKER_FRAGMENTATION"
    POSSIBLE_DUPLICATE = "POSSIBLE_DUPLICATE"
    POSSIBLE_WHISPER_REPETITION = "POSSIBLE_WHISPER_REPETITION"
    UNICODE_REPLACEMENT_CHARACTER = "UNICODE_REPLACEMENT_CHARACTER"
    NON_MONOTONIC_SOURCE_TIMESTAMPS = "NON_MONOTONIC_SOURCE_TIMESTAMPS"
    SEGMENT_ORDER_ANOMALY = "SEGMENT_ORDER_ANOMALY"
    MISSING_VIDEO_METADATA = "MISSING_VIDEO_METADATA"
    ZERO_SEGMENT_VIDEO = "ZERO_SEGMENT_VIDEO"
    UTTERANCE_NON_CONTIGUOUS_SEGMENTS = "UTTERANCE_NON_CONTIGUOUS_SEGMENTS"
    UTTERANCE_NON_MONOTONIC_SEGMENTS = "UTTERANCE_NON_MONOTONIC_SEGMENTS"
    UTTERANCE_INVALID_TIME_RANGE = "UTTERANCE_INVALID_TIME_RANGE"
    MALFORMED_INPUT = "MALFORMED_INPUT"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"

class SpeakerResolutionStatus(str, Enum):
    UNRESOLVED = "unresolved"
    CONFIRMED = "confirmed"
    CANDIDATE = "candidate"

class TranscriptStatus(str, Enum):
    OK = "OK"
    EMPTY = "EMPTY"
    NO_SPEECH = "NO_SPEECH"
    TRANSCRIPTION_FAILED = "TRANSCRIPTION_FAILED"
    MALFORMED_SOURCE = "MALFORMED_SOURCE"
    UNKNOWN = "UNKNOWN"

class VideoMetadata(BaseModel):
    video_id: str
    youtube_id: Optional[str] = None
    youtube_url: Optional[str] = None
    title: Optional[str] = None
    upload_date: Optional[str] = None
    duration: Optional[float] = None
    channel: Optional[str] = None
    source_filename: str
    transcript_status: TranscriptStatus = TranscriptStatus.UNKNOWN
    segment_count: int = 0
    metadata_source: Optional[str] = None
    metadata_fetched_at: Optional[str] = None

class SpeakerInfo(BaseModel):
    raw_label: str
    speaker_instance_id: str
    canonical_person_id: Optional[str] = None
    resolution_status: SpeakerResolutionStatus = SpeakerResolutionStatus.UNRESOLVED

class TextData(BaseModel):
    raw: str
    normalized: Optional[str] = None

class LanguageData(BaseModel):
    primary: Optional[str] = None
    detected: List[str] = Field(default_factory=list)
    mixed: bool = False
    scripts: List[str] = Field(default_factory=list)

class QualityInfo(BaseModel):
    flags: List[QualityFlagType] = Field(default_factory=list)
    confidence: Optional[float] = None

class SourceInfo(BaseModel):
    transcript_file: str
    segment_index: int

class Segment(BaseModel):
    segment_id: str
    video_id: str
    start: Optional[float] = None
    end: Optional[float] = None
    speaker: SpeakerInfo
    text: TextData
    language: LanguageData = Field(default_factory=LanguageData)
    quality: QualityInfo = Field(default_factory=QualityInfo)
    source: SourceInfo

class Utterance(BaseModel):
    utterance_id: str
    source_segment_ids: List[str]
    video_id: str
    start: Optional[float] = None
    end: Optional[float] = None
    speaker_instance_id: str
    text_raw_joined: str
    text_normalized_joined: Optional[str] = None

class ProcessingChunk(BaseModel):
    chunk_id: str
    utterance_id: Optional[str] = None
    speaker_instance_id: str
    start_time: float
    end_time: float
    source_segment_ids: List[str]
    text: str

class SpeakerInstance(BaseModel):
    speaker_instance_id: str
    video_id: str
    raw_label: str
    canonical_person_id: Optional[str] = None

class Person(BaseModel):
    person_id: str
    canonical_name: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    status: SpeakerResolutionStatus = SpeakerResolutionStatus.UNRESOLVED

class SpeakerIdentityCandidate(BaseModel):
    type: str = "speaker_reassignment_candidate"
    video_id: str
    segment_id: str
    original: str
    proposed: str
    confidence: float
    reason: List[str]
