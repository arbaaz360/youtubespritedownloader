import sqlite3
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.schema import VideoMetadata, Segment, Utterance, SpeakerInstance, Person, ProcessingChunk

class CorpusDatabase:
    def __init__(self, db_path: Path, create_tables: bool = False):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        if create_tables:
            self._create_tables()

    def _create_tables(self):
        # We will drop and recreate tables for this refactor to ensure strict schema adherence
        self.conn.execute("DROP TABLE IF EXISTS videos")
        self.conn.execute("DROP TABLE IF EXISTS segments")
        self.conn.execute("DROP TABLE IF EXISTS utterances")
        self.conn.execute("DROP TABLE IF EXISTS processing_chunks")
        self.conn.execute("DROP TABLE IF EXISTS speaker_instances")
        self.conn.execute("DROP TABLE IF EXISTS persons")
        
        self.conn.execute('''
        CREATE TABLE videos (
            video_id TEXT PRIMARY KEY,
            youtube_id TEXT,
            youtube_url TEXT,
            title TEXT,
            upload_date TEXT,
            duration REAL,
            channel TEXT,
            source_filename TEXT,
            transcript_status TEXT,
            segment_count INTEGER,
            metadata_source TEXT,
            metadata_fetched_at TEXT
        )
        ''')

        self.conn.execute('''
        CREATE TABLE segments (
            segment_id TEXT PRIMARY KEY,
            video_id TEXT,
            start REAL,
            end REAL,
            speaker_instance_id TEXT,
            raw_label TEXT,
            text_raw TEXT,
            text_normalized TEXT,
            language_json TEXT,
            quality_json TEXT,
            confidence REAL,
            source_file TEXT,
            source_index INTEGER,
            FOREIGN KEY(video_id) REFERENCES videos(video_id)
        )
        ''')

        self.conn.execute('''
        CREATE TABLE utterances (
            utterance_id TEXT PRIMARY KEY,
            video_id TEXT,
            start REAL,
            end REAL,
            speaker_instance_id TEXT,
            text_raw_joined TEXT,
            text_normalized_joined TEXT,
            source_segment_ids_json TEXT,
            FOREIGN KEY(video_id) REFERENCES videos(video_id)
        )
        ''')

        self.conn.execute('''
        CREATE TABLE processing_chunks (
            chunk_id TEXT PRIMARY KEY,
            utterance_id TEXT,
            speaker_instance_id TEXT,
            start_time REAL,
            end_time REAL,
            text TEXT,
            source_segment_ids_json TEXT
        )
        ''')

        self.conn.execute('''
        CREATE TABLE speaker_instances (
            speaker_instance_id TEXT PRIMARY KEY,
            video_id TEXT,
            raw_label TEXT,
            canonical_person_id TEXT
        )
        ''')

        self.conn.execute('''
        CREATE TABLE persons (
            person_id TEXT PRIMARY KEY,
            canonical_name TEXT,
            aliases_json TEXT,
            status TEXT
        )
        ''')
        self.conn.commit()

    def insert_video(self, video: VideoMetadata):
        self.conn.execute('''
        INSERT OR REPLACE INTO videos 
        (video_id, youtube_id, youtube_url, title, upload_date, duration, channel, source_filename, transcript_status, segment_count, metadata_source, metadata_fetched_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            video.video_id, video.youtube_id, video.youtube_url, video.title,
            video.upload_date, video.duration, video.channel, video.source_filename,
            video.transcript_status.value, video.segment_count, video.metadata_source, video.metadata_fetched_at
        ))
        self.conn.commit()

    def insert_segment(self, segment: Segment):
        self.conn.execute('''
        INSERT OR REPLACE INTO segments 
        (segment_id, video_id, start, end, speaker_instance_id, raw_label, text_raw, text_normalized, language_json, quality_json, confidence, source_file, source_index)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            segment.segment_id, segment.video_id, segment.start, segment.end,
            segment.speaker.speaker_instance_id, segment.speaker.raw_label,
            segment.text.raw, segment.text.normalized,
            segment.language.model_dump_json(), segment.quality.model_dump_json(),
            segment.quality.confidence,
            segment.source.transcript_file, segment.source.segment_index
        ))
        self.conn.commit()

    def insert_utterance(self, utterance: Utterance):
        self.conn.execute('''
        INSERT OR REPLACE INTO utterances 
        (utterance_id, video_id, start, end, speaker_instance_id, text_raw_joined, text_normalized_joined, source_segment_ids_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            utterance.utterance_id, utterance.video_id, utterance.start, utterance.end,
            utterance.speaker_instance_id, utterance.text_raw_joined, utterance.text_normalized_joined,
            json.dumps(utterance.source_segment_ids)
        ))
        self.conn.commit()
        
    def insert_processing_chunk(self, chunk: ProcessingChunk):
        self.conn.execute('''
        INSERT OR REPLACE INTO processing_chunks 
        (chunk_id, utterance_id, speaker_instance_id, start_time, end_time, text, source_segment_ids_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            chunk.chunk_id, chunk.utterance_id, chunk.speaker_instance_id, 
            chunk.start_time, chunk.end_time, chunk.text, json.dumps(chunk.source_segment_ids)
        ))
        self.conn.commit()

    def insert_speaker_instance(self, instance: SpeakerInstance):
        self.conn.execute('''
        INSERT OR REPLACE INTO speaker_instances 
        (speaker_instance_id, video_id, raw_label, canonical_person_id)
        VALUES (?, ?, ?, ?)
        ''', (
            instance.speaker_instance_id, instance.video_id, 
            instance.raw_label, instance.canonical_person_id
        ))
        self.conn.commit()

    def insert_person(self, person: Person):
        self.conn.execute('''
        INSERT OR REPLACE INTO persons 
        (person_id, canonical_name, aliases_json, status)
        VALUES (?, ?, ?, ?)
        ''', (
            person.person_id, person.canonical_name, 
            json.dumps(person.aliases), person.status.value
        ))
        self.conn.commit()
        
    def get_all_segments(self) -> List[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM segments ORDER BY video_id, start, source_index").fetchall()
