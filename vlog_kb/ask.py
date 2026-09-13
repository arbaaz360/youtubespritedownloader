import argparse
from openai import OpenAI

from .config import cfg
from .retriever import search_knowledge
from .database import get_db_connection

def format_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"

def get_video_filename(video_id: str) -> str:
    with get_db_connection() as conn:
        cursor = conn.execute("SELECT filename FROM videos WHERE video_id = ?", (video_id,))
        row = cursor.fetchone()
        return row["filename"] if row else video_id

def ask_question(question: str):
    """
    RAG over the retrieved vlog semantic knowledge base.
    """
    print(f"Searching knowledge base for: '{question}'...\n")
    
    # 1. Retrieve evidence
    evidence_chunks = search_knowledge(question, limit=5)
    
    if not evidence_chunks:
        print("No evidence found in the archive.")
        return
        
    # 2. Format evidence for the LLM
    evidence_text = ""
    for i, chunk in enumerate(evidence_chunks):
        filename = get_video_filename(chunk['video_id'])
        time_str = format_time(chunk['start'])
        evidence_text += f"\nEvidence {i+1}:\n"
        evidence_text += f"[Video: {filename} @ {time_str}]\n"
        evidence_text += f"Transcript: \"{chunk['text']}\"\n"
        
    # 3. Prompt the LLM
    client = OpenAI(base_url=cfg.llm.base_url, api_key=cfg.llm.api_key)
    
    system_prompt = """
You are an AI assistant answering questions about a vlogger based ONLY on the provided transcript evidence.
Your answers must cite the source video and timestamp exactly as provided in the evidence (e.g., [Video: name.mp4 @ 05:21]).
Do not invent information. If the evidence does not contain the answer, say "I don't have sufficient evidence in the archive."
Be conversational but grounded in the facts. Provide the direct quote if relevant.
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Question: {question}\n\n{evidence_text}"}
    ]
    
    response = client.chat.completions.create(
        model=cfg.llm.model,
        messages=messages,
        temperature=0.3
    )
    
    # 4. Print the result
    print("--- Answer ---")
    print(response.choices[0].message.content)
    print("\n--- Supporting Evidence ---")
    for i, chunk in enumerate(evidence_chunks):
        filename = get_video_filename(chunk['video_id'])
        print(f"{i+1}. [Video: {filename} @ {format_time(chunk['start'])}] (Similarity: {chunk['score']:.2f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask questions against the Vlog Knowledge Base")
    parser.add_argument("question", type=str, help="The question to ask")
    args = parser.parse_args()
    
    ask_question(args.question)
