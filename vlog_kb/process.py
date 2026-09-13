import argparse
import logging
from pathlib import Path

from .database import init_db, get_db_connection
from .video_repo import inventory_videos
from .audio_extractor import extract_audio, cleanup_audio
from .transcriber import transcribe_audio
from .diarizer import diarize_audio
from .speaker_identifier import extract_speaker_embeddings, map_local_to_global_speakers
from .knowledge_extractor import extract_knowledge
from .retriever import index_transcripts

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def process_video(video_id: str, filepath: str):
    """Runs the pipeline for a single video."""
    logger.info(f"--- Processing video: {video_id} ---")
    
    # 1. Extract Audio
    audio_path = extract_audio(filepath, video_id)
    if not audio_path:
        logger.error(f"Skipping {video_id} due to audio extraction failure.")
        return
        
    # 2. Transcribe Audio
    transcript = transcribe_audio(audio_path, video_id)
    
    # Clean up large WAV file if transcription succeeded
    if transcript:
        # 3. Save transcript segments into SQLite database
        with get_db_connection() as conn:
            # Delete old segments if reprocessing
            conn.execute("DELETE FROM transcript_segments WHERE video_id = ?", (video_id,))
            conn.execute("DELETE FROM transcript_words WHERE segment_id IN (SELECT id FROM transcript_segments WHERE video_id = ?)", (video_id,))
            
            for seg in transcript["segments"]:
                cursor = conn.execute("""
                    INSERT INTO transcript_segments (video_id, start_time, end_time, text)
                    VALUES (?, ?, ?, ?)
                """, (video_id, seg["start"], seg["end"], seg["text"]))
                
                seg_id = cursor.lastrowid
                
                if "words" in seg:
                    for w in seg["words"]:
                        conn.execute("""
                            INSERT INTO transcript_words (segment_id, start_time, end_time, word, probability)
                            VALUES (?, ?, ?, ?, ?)
                        """, (seg_id, w["start"], w["end"], w["word"], w["probability"]))
            
            # Mark status
            conn.execute("UPDATE videos SET status = 'TRANSCRIBED', updated_at = CURRENT_TIMESTAMP WHERE video_id = ?", (video_id,))
            conn.commit()
            logger.info(f"Saved transcript for {video_id} to database.")
            
    # 4. Diarization (Optional / Next step)
    segments = diarize_audio(audio_path, video_id) 
    if segments:
        extract_speaker_embeddings(audio_path, segments, video_id)
        map_local_to_global_speakers(video_id)
    
    # 5. Knowledge Extraction
    extract_knowledge(video_id)
    
    # 6. Indexing
    index_transcripts(video_id)
    
    # Mark complete
    with get_db_connection() as conn:
        conn.execute("UPDATE videos SET status = 'COMPLETE', updated_at = CURRENT_TIMESTAMP WHERE video_id = ?", (video_id,))
        conn.commit()
        
    # Clean up large WAV file at the very end
    cleanup_audio(video_id)

def main():
    parser = argparse.ArgumentParser(description="Vlog Knowledge Base Pipeline")
    parser.add_argument("--init", action="store_true", help="Initialize database and inventory videos")
    parser.add_argument("--video", type=str, help="Process a specific video ID")
    parser.add_argument("--limit", type=int, default=3, help="Limit number of videos to process (default 3)")
    
    args = parser.parse_args()
    
    if args.init:
        init_db()
        inventory_videos()
        
    with get_db_connection() as conn:
        if args.video:
            cursor = conn.execute("SELECT video_id, filepath FROM videos WHERE video_id = ?", (args.video,))
            videos = cursor.fetchall()
        else:
            # Pick discovered videos up to limit
            cursor = conn.execute("SELECT video_id, filepath FROM videos WHERE status = 'DISCOVERED' LIMIT ?", (args.limit,))
            videos = cursor.fetchall()
            
    if not videos:
        logger.info("No videos found to process.")
        return
        
    for v in videos:
        try:
            process_video(v["video_id"], v["filepath"])
        except Exception as e:
            logger.error(f"Error processing video {v['video_id']}: {e}", exc_info=True)
            with get_db_connection() as conn:
                conn.execute("UPDATE videos SET status = 'FAILED', updated_at = CURRENT_TIMESTAMP WHERE video_id = ?", (v["video_id"],))
                conn.commit()

if __name__ == "__main__":
    main()
