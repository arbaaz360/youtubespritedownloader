import sqlite3
from pathlib import Path
from contextlib import contextmanager
import logging

from .config import cfg

logger = logging.getLogger(__name__)

def get_db_path() -> Path:
    # "sqlite:///X:/..." -> "X:/..."
    conn_str = cfg.database.connection_string
    if conn_str.startswith("sqlite:///"):
        return Path(conn_str[len("sqlite:///") :])
    return Path(conn_str)

@contextmanager
def get_db_connection():
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(db_path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        # WAL mode is better for concurrent reads/writes
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
    finally:
        conn.close()

def init_db():
    logger.info(f"Initializing database at {get_db_path()}")
    with get_db_connection() as conn:
        # State tracking
        conn.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                file_hash TEXT,
                file_size INTEGER,
                duration REAL,
                upload_date TEXT,
                youtube_id TEXT,
                status TEXT DEFAULT 'DISCOVERED',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Transcripts
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transcript_segments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                text TEXT NOT NULL,
                speaker_local_id TEXT,
                speaker_global_id TEXT,
                FOREIGN KEY(video_id) REFERENCES videos(video_id)
            )
        """)
        
        # Word-level timestamps (optional, for direct citation jumping)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transcript_words (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                segment_id INTEGER NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                word TEXT NOT NULL,
                probability REAL,
                FOREIGN KEY(segment_id) REFERENCES transcript_segments(id)
            )
        """)

        # Entities / Speakers
        conn.execute("""
            CREATE TABLE IF NOT EXISTS global_speakers (
                global_id TEXT PRIMARY KEY,
                canonical_name TEXT,
                is_primary BOOLEAN DEFAULT 0
            )
        """)
        
        conn.execute("""
            CREATE TABLE IF NOT EXISTS speaker_aliases (
                global_id TEXT NOT NULL,
                alias TEXT NOT NULL,
                FOREIGN KEY(global_id) REFERENCES global_speakers(global_id)
            )
        """)
        
        # Extracted Knowledge
        conn.execute("""
            CREATE TABLE IF NOT EXISTS extracted_facts (
                fact_id TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                predicate TEXT NOT NULL,
                object TEXT NOT NULL,
                fact_type TEXT DEFAULT 'EXPLICIT',
                confidence REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Provenance Evidence
        conn.execute("""
            CREATE TABLE IF NOT EXISTS fact_evidence (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_id TEXT NOT NULL,
                video_id TEXT NOT NULL,
                start_time REAL NOT NULL,
                end_time REAL NOT NULL,
                exact_quote TEXT NOT NULL,
                FOREIGN KEY(fact_id) REFERENCES extracted_facts(fact_id),
                FOREIGN KEY(video_id) REFERENCES videos(video_id)
            )
        """)
        
        conn.commit()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_db()