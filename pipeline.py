"""
Main pipeline orchestrating on-prem AI assistant components.
This script acts as the entry point to test the integration of all four components:
LLM Serving (A), RAG Pipeline (B), ASR (C), and PII Redaction (D).
"""

import asyncio
import os

from component_b_rag.ingest import load_document, chunk_text
from component_b_rag.embed import embed_texts, embed_query
from component_b_rag.store import store_documents, retrieve

from component_c_asr.transcribe import transcribe_audio
from component_d_pii.redactor import redact_pii

# We consume the already-built async client from component_a
from component_a_llm.client import generate_completion


def initialize_rag_database(doc_path: str):
    """
    Since we use an Ephemeral Chroma DB, we must ingest our corpus upon execution.
    In a real production environment, this step would be decoupled into a scheduled cron job.
    """
    print(f"\n--- 1. Initializing RAG DB with {doc_path} ---")
    doc_text = load_document(doc_path)
    chunks = chunk_text(doc_text)
    
    # Batch embedding can be slow on CPU, but typically distiluse takes a few seconds.
    print(f"Embedding {len(chunks)} chunks...")
    embeddings = embed_texts(chunks)
    store_documents(chunks, embeddings)
    print("RAG Database initialized.\n")

async def run_pipeline(audio_path: str):
    """
    Executes the full data flow: Audio -> ASR -> PII -> RAG -> LLM -> Answer
    """
    # Step 1: Voice Transcription (Component C)
    print("--- 2. ASR Phase ---")
    raw_query = transcribe_audio(audio_path)
    
    # Step 2: Redaction (Component D)
    print("\n--- 3. PII Redaction Phase ---")
    redacted_query = redact_pii(raw_query)
    
    # Step 3: Retrieval (Component B)
    print("\n--- 4. RAG Retrieval Phase ---")
    q_embedding = embed_query(redacted_query)
    
    # We retrieve the top 2 most matching chunks
    contexts = retrieve(q_embedding, top_k=2)
    if not contexts:
        print("Could not retrieve relevant context for the query. Will answer without context.")
        context_str = ""
    else:
        context_str = "\n\n".join(contexts)
        print(f"Retrieved {len(contexts)} contexts successfully.")

    # Step 4: LLM Generation (Component A)
    print("\n--- 5. LLM Generation Phase ---")
    
    # We explicitly guide the model in German to use the context.
    final_prompt = (
        "Beantworte die folgende Frage basierend auf dem bereitgestellten Kontext.\n\n"
        f"Kontext:\n{context_str}\n\n"
        f"Frage: {redacted_query}\n\n"
        "Antwort:"
    )
    
    print("Executing final prompt against Ollama API...")
    try:
        # Note: Ollama must be running for this to work (`ollama run phi3:mini`)
        answer, latency = await generate_completion(final_prompt, timeout_s=120.0)
        print(f"\n--- Final Output ---")
        print(f"Answer: {answer}")
        print(f"LLM Latency: {latency:.2f} ms")
    except Exception as e:
        print(f"Error communicating with local LLM. Did you start Ollama? Error: {e}")

def main():
    import argparse

    # Allow overriding the audio file from the command line, e.g.:
    #   python pipeline.py --audio data/audio_samples/05_hard_multi_entity.mp3
    parser = argparse.ArgumentParser(description="On-Prem AI Pipeline")
    parser.add_argument(
        "--audio",
        default="data/test_query.mp3",
        help="Path to the input MP3/WAV audio file (default: data/test_query.mp3)"
    )
    args = parser.parse_args()

    doc_file = "data/dsgvo_wikipedia.txt"
    audio_file = args.audio

    # Validate files exist
    if not os.path.exists(doc_file) or not os.path.exists(audio_file):
        print("Run `python setup_data.py` first to generate the test data.")
        return

    initialize_rag_database(doc_file)
    asyncio.run(run_pipeline(audio_file))

if __name__ == "__main__":
    main()
