import json
import logging
from typing import List, Dict, Any
from pydantic import BaseModel, Field
from openai import OpenAI

from .config import cfg
from .database import get_db_connection

logger = logging.getLogger(__name__)

class Fact(BaseModel):
    subject: str = Field(description="The person or entity the fact is about (e.g., 'Vlogger', 'Rahul')")
    predicate: str = Field(description="The relationship or action (e.g., 'travelled_to', 'born_in', 'bought', 'friend_of')")
    object: str = Field(description="The target of the predicate (e.g., 'Dubai', '1995', 'Honda City', 'Rahul')")
    fact_type: str = Field(description="Must be one of: 'EXPLICIT', 'INFERRED', 'OPINION'")
    event_date: str = Field(description="Date or approximate timeframe of the event if mentioned, or 'Unknown'", default="Unknown")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")
    exact_quote: str = Field(description="The exact substring from the transcript that proves this fact")

class KnowledgeExtraction(BaseModel):
    facts: List[Fact]

def get_llm_client() -> OpenAI:
    return OpenAI(
        base_url=cfg.llm.base_url,
        api_key=cfg.llm.api_key
    )

def chunk_transcript(segments: list[dict], chunk_duration_sec: int = 180, overlap_sec: int = 30) -> list[dict]:
    """
    Chunks a transcript into overlapping semantic windows based on time.
    """
    if not segments:
        return []
        
    chunks = []
    current_chunk = []
    chunk_start_time = segments[0]['start']
    
    for seg in segments:
        current_chunk.append(seg)
        # If the chunk spans more than the max duration, save it
        if seg['end'] - chunk_start_time >= chunk_duration_sec:
            text = " ".join([s['text'] for s in current_chunk])
            chunks.append({
                "start": current_chunk[0]['start'],
                "end": current_chunk[-1]['end'],
                "text": text,
                "segments": current_chunk.copy()
            })
            
            # Start a new chunk, keeping overlap elements
            overlap_start = seg['end'] - overlap_sec
            current_chunk = [s for s in current_chunk if s['end'] > overlap_start]
            chunk_start_time = current_chunk[0]['start'] if current_chunk else seg['end']
            
    if current_chunk:
        text = " ".join([s['text'] for s in current_chunk])
        chunks.append({
            "start": current_chunk[0]['start'],
            "end": current_chunk[-1]['end'],
            "text": text,
            "segments": current_chunk
        })
        
    return chunks

def extract_knowledge(video_id: str):
    """
    Reads the transcript for a video, chunks it, and uses local LLM to extract facts.
    """
    logger.info(f"Extracting knowledge for {video_id}...")
    
    # 1. Fetch transcript segments
    with get_db_connection() as conn:
        cursor = conn.execute(
            "SELECT id, start_time, end_time, text, speaker_global_id FROM transcript_segments WHERE video_id = ? ORDER BY start_time",
            (video_id,)
        )
        segments = []
        for row in cursor.fetchall():
            segments.append({
                "id": row["id"],
                "start": row["start_time"],
                "end": row["end_time"],
                "text": row["text"],
                "speaker": row["speaker_global_id"] or "Unknown"
            })
            
    if not segments:
        logger.warning(f"No transcript segments found for {video_id}")
        return
        
    chunks = chunk_transcript(segments)
    logger.info(f"Created {len(chunks)} overlapping chunks for analysis.")
    
    client = get_llm_client()
    extracted_facts_all = []
    
    for i, chunk in enumerate(chunks):
        prompt = f"""
You are an expert archivist analyzing a YouTube vlog transcript.
Extract durable knowledge (atomic facts, events, relationships, opinions) about the people mentioned.

Transcript Chunk [{chunk['start']:.1f}s - {chunk['end']:.1f}s]:
{chunk['text']}

Extract facts into structured JSON matching the provided schema.
Only extract facts that are meaningfully useful for a long-term biographical knowledge base.
If a fact is a subjective opinion, mark it as 'OPINION'.
If it is directly stated, mark it as 'EXPLICIT'.
If it is implied, mark it as 'INFERRED'.
Ensure the exact_quote is verbatim from the text.
"""
        try:
            response = client.chat.completions.create(
                model=cfg.llm.model,
                messages=[
                    {"role": "system", "content": "You extract biographical facts from vlogs."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_schema", "json_schema": {"name":"KnowledgeExtraction", "schema": KnowledgeExtraction.model_json_schema()}},
                temperature=0.1
            )
            
            result_json = response.choices[0].message.content
            if result_json:
                data = json.loads(result_json)
                if "facts" in data:
                    for fact in data["facts"]:
                        # Append metadata to fact
                        fact["video_id"] = video_id
                        fact["chunk_start"] = chunk["start"]
                        fact["chunk_end"] = chunk["end"]
                        extracted_facts_all.append(fact)
                        
            logger.info(f"Processed chunk {i+1}/{len(chunks)}: Found {len(data.get('facts', []))} facts.")
        except Exception as e:
            logger.error(f"Failed to extract facts for chunk {i}: {e}")
            
    # 2. Save facts to database
    import uuid
    with get_db_connection() as conn:
        for fact in extracted_facts_all:
            fact_id = str(uuid.uuid4())
            conn.execute("""
                INSERT INTO extracted_facts (fact_id, subject, predicate, object, fact_type, confidence)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (fact_id, fact["subject"], fact["predicate"], fact["object"], fact["fact_type"], fact["confidence"]))
            
            conn.execute("""
                INSERT INTO fact_evidence (fact_id, video_id, start_time, end_time, exact_quote)
                VALUES (?, ?, ?, ?, ?)
            """, (fact_id, fact["video_id"], fact["chunk_start"], fact["chunk_end"], fact["exact_quote"]))
            
        conn.execute("UPDATE videos SET status = 'EXTRACTED', updated_at = CURRENT_TIMESTAMP WHERE video_id = ?", (video_id,))
        conn.commit()
        
    logger.info(f"Knowledge extraction complete for {video_id}. Extracted {len(extracted_facts_all)} total facts.")
