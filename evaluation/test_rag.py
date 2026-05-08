import asyncio
import os
import sys

# Append parent dir so we can import components directly if running from inside /evaluation/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from component_b_rag.ingest import load_document, chunk_text
from component_b_rag.embed import embed_texts, embed_query
from component_b_rag.store import store_documents, retrieve
from component_a_llm.client import generate_completion

def setup_test_db():
    print("Setting up test database...")
    doc_path = os.path.join(os.path.dirname(__file__), "..", "data", "dsgvo_wikipedia.txt")
    if not os.path.exists(doc_path):
        raise FileNotFoundError(f"Missing {doc_path}. Run setup_data.py first.")
    
    doc_text = load_document(doc_path)
    chunks = chunk_text(doc_text)
    embeddings = embed_texts(chunks)
    store_documents(chunks, embeddings)
    print("Database ready.")

async def ask_rag(question: str) -> str:
    """Helper purely for text-based RAG evaluation (skipping ASR/PII to isolate RAG)."""
    q_embedding = embed_query(question)
    contexts = retrieve(q_embedding, top_k=2)
    context_str = "\n".join(contexts) if contexts else "Kein Kontext verfügbar."
    
    prompt = (
        "Beantworte die folgende Frage basierend auf dem Kontext.\n\n"
        f"Kontext:\n{context_str}\n\n"
        f"Frage: {question}\n\nAntwort:"
    )
    
    try:
        answer, _ = await generate_completion(prompt)
        return answer
    except Exception as e:
        return f"ERROR: {e}"

async def run_tests():
    """
    Evaluates 10 Q&A pairs covering a range of difficulty levels:
      - Easy factual lookups (expected to succeed)
      - Moderate reasoning questions (may partially succeed)
      - Hard/specific questions (honest failure cases for the slide deck)

    The task brief explicitly values honest failure analysis over fake success,
    so we deliberately include questions that may expose the pipeline's limits.
    """
    tests = [
        # ---- EASY: Direct factual lookups (these should almost always succeed) ----
        (
            "Wofür steht die Abkürzung DSGVO?",
            "Datenschutz-Grundverordnung",
            "EASY"
        ),
        (
            "Wann trat die DSGVO in Kraft?",
            "25. Mai 2018",
            "EASY"
        ),
        (
            "Gilt die DSGVO nur in Deutschland?",
            "Gilt in der gesamten Europäischen Union",
            "EASY"
        ),
        (
            "Was ist das Ziel der DSGVO?",
            "Schutz personenbezogener Daten",
            "EASY"
        ),
        (
            "Was sind personenbezogene Daten laut DSGVO?",
            "Informationen, die sich auf eine identifizierbare Person beziehen",
            "EASY"
        ),

        # ---- MEDIUM: Requires retrieving slightly more specific chunks ----
        (
            "Wer muss sich an die DSGVO halten?",
            "Unternehmen und Behörden, die personenbezogene Daten verarbeiten",
            "MEDIUM"
        ),
        (
            "Was ist eine Aufsichtsbehörde laut DSGVO?",
            "Unabhängige Behörde zur Überwachung der DSGVO (z.B. BfDI in Deutschland)",
            "MEDIUM"
        ),
        (
            "Was ist ein Verarbeitungsverzeichnis?",
            "Dokumentation aller Datenverarbeitungsvorgänge im Unternehmen",
            "MEDIUM"
        ),

        # ---- HARD: Detailed/specific — may expose chunking or retrieval limits ----
        (
            "Wie hoch ist das maximale Bußgeld bei DSGVO-Verstößen?",
            "Bis zu 20 Millionen Euro oder 4% des weltweiten Jahresumsatzes",
            "HARD"
        ),
        (
            "Was besagt Artikel 17 der DSGVO?",
            "Recht auf Löschung ('Recht auf Vergessenwerden')",
            "HARD — This tests whether the chunker preserved specific Article numbers"
        ),
    ]

    print("\n--- Running 10 Q&A Evaluation Tests ---")
    print("(EASY/MEDIUM/HARD labels indicate expected difficulty for slides)\n")

    results_log = []
    for i, (q, expected_hint, difficulty) in enumerate(tests, 1):
        print(f"[Test {i:02d}] [{difficulty}]")
        print(f"  Q: {q}")
        print(f"  Expected concept: {expected_hint}")

        answer = await ask_rag(q)
        print(f"  A: {answer}")
        print()

        results_log.append({
            "test": i,
            "difficulty": difficulty,
            "question": q,
            "expected": expected_hint,
            "answer": answer,
        })

    # Save results to a file so we can paste them directly into the slide deck
    import json
    results_path = os.path.join(os.path.dirname(__file__), "qa_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_log, f, ensure_ascii=False, indent=2)
    print(f"Results saved to {results_path} — use these for your slide deck!")
    print("\nHonest Assessment: Review the HARD questions above for any failures to discuss in slides.")

if __name__ == "__main__":
    setup_test_db()
    asyncio.run(run_tests())
