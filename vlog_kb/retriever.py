import logging
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from openai import OpenAI

from .config import cfg
from .database import get_db_connection

logger = logging.getLogger(__name__)

# Qdrant Client
_qdrant = None
def get_qdrant_client() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=cfg.qdrant.url)
        # Ensure collection exists
        if not _qdrant.collection_exists(cfg.qdrant.collection_name):
            _qdrant.create_collection(
                collection_name=cfg.qdrant.collection_name,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE), # Assuming nomic-embed-text size
            )
    return _qdrant

def get_embedding(text: str) -> list[float]:
    """Generates an embedding using LM Studio's embedding model endpoint."""
    client = OpenAI(base_url=cfg.llm.base_url, api_key=cfg.llm.api_key)
    response = client.embeddings.create(
        input=text,
        model="text-embedding-nomic-embed-text-v1.5" # As seen in LM Studio
    )
    return response.data[0].embedding

def index_transcripts(video_id: str):
    """
    Indexes the semantic chunks of a video's transcript into Qdrant.
    """
    logger.info(f"Indexing transcripts for {video_id} into Qdrant...")
    from .knowledge_extractor import chunk_transcript
    
    with get_db_connection() as conn:
        cursor = conn.execute("SELECT id, start_time, end_time, text, speaker_global_id FROM transcript_segments WHERE video_id = ? ORDER BY start_time", (video_id,))
        segments = [{"id": r["id"], "start": r["start_time"], "end": r["end_time"], "text": r["text"], "speaker": r["speaker_global_id"]} for r in cursor.fetchall()]
        
    if not segments:
        return
        
    chunks = chunk_transcript(segments, chunk_duration_sec=60, overlap_sec=10)
    
    client = get_qdrant_client()
    points = []
    
    import uuid
    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk["text"])
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_id}_{chunk['start']}"))
        
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "video_id": video_id,
                    "start": chunk["start"],
                    "end": chunk["end"],
                    "text": chunk["text"],
                    "speakers": list(set([s.get("speaker", "Unknown") for s in chunk["segments"]]))
                }
            )
        )
        
    if points:
        client.upsert(
            collection_name=cfg.qdrant.collection_name,
            points=points
        )
    logger.info(f"Indexed {len(points)} chunks for {video_id}.")

def search_knowledge(query: str, limit: int = 5) -> list[dict]:
    """
    Performs a hybrid search (Vector search against transcripts + SQLite facts).
    For now, implements the vector semantic search portion.
    """
    client = get_qdrant_client()
    query_vector = get_embedding(query)
    
    search_result = client.query_points(
        collection_name=cfg.qdrant.collection_name,
        query=query_vector,
        limit=limit
    )
    
    results = []
    for hit in search_result.points:
        results.append({
            "score": hit.score,
            "video_id": hit.payload["video_id"],
            "start": hit.payload["start"],
            "end": hit.payload["end"],
            "text": hit.payload["text"]
        })
        
    # In a full implementation, we would ALSO query the SQLite `extracted_facts`
    # and combine the results.
    return results
