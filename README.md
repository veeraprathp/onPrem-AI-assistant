# On-Prem AI Assistant
### Miinla GmbH — Master's Thesis Applicant Assessment

A fully local, end-to-end AI pipeline for German-language enterprise documents.
**No data leaves your machine.** No cloud API keys required.

---

## What This Does

This prototype demonstrates a GDPR-compliant AI assistant that chains four components together:

```
Audio clip (MP3) --> Whisper ASR --> Transcript
    --> spaCy PII Redaction --> Redacted query
        --> ChromaDB RAG Retrieval --> Relevant context
            --> Ollama LLM (phi3:mini) --> Final answer
```

All processing happens locally on your laptop — no OpenAI, no Azure, no external API calls.

---

## Hardware Used

| Item | Spec |
|------|------|
| CPU | Intel Core i5 (no GPU) |
| RAM | 8 GB |
| OS | Windows 11 |

> The pipeline runs fully on CPU. Expect ~8–12 seconds LLM latency per query on similar hardware.
> Model choices (phi3:mini, Whisper base, distiluse) were all selected for CPU compatibility.

---

## Project Structure

```
OnPrem AI Assistant/
 ├── README.md                       <- You are here
 ├── pipeline.py                     <- End-to-end entry point (run this)
 ├── setup_data.py                   <- Generates test data (Wikipedia + audio)
 ├── requirements.txt                <- Pinned dependencies
 ├── UPDATES.md                      <- Design log & slide deck notes
 │
 ├── component_a_llm/                <- LLM serving via Ollama + FastAPI
 │   ├── app.py                      <- FastAPI endpoint (POST /complete)
 │   ├── client.py                   <- Async Ollama client used by pipeline
 │   └── config.py                   <- Model/URL config (env overridable)
 │
 ├── component_b_rag/                <- RAG pipeline (ingest, embed, store, retrieve)
 │   ├── ingest.py                   <- Document loader + custom German chunker
 │   ├── embed.py                    <- Sentence-transformer embedding
 │   └── store.py                    <- ChromaDB vector store (ephemeral)
 │
 ├── component_c_asr/
 │   └── transcribe.py               <- Whisper transcription (ffmpeg-patched)
 │
 ├── component_d_pii/
 │   └── redactor.py                 <- spaCy NER-based PII masking
 │
 ├── data/
 │   ├── dsgvo_wikipedia.txt         <- German Wikipedia DSGVO article (knowledge base)
 │   ├── test_query.mp3              <- Default input audio
 │   └── audio_samples/             <- 6 demo audio files (see below)
 │
 └── evaluation/
     ├── test_rag.py                 <- 10 Q&A RAG evaluation tests
     ├── test_pii.py                 <- 8 PII redaction tests
     ├── generate_audio_samples.py   <- Generates audio_samples/ folder
     └── qa_results.json            <- Saved results from last test run
```

---

## Quick Setup (from a clean environment)

### Prerequisites

1. **Python 3.11+** (tested on 3.11)
2. **[uv](https://github.com/astral-sh/uv)** package manager (`pip install uv`)
3. **[Ollama](https://ollama.com/)** installed and running

### Step 1 — Clone & install dependencies

```bash
git clone <your-repo-url>
cd "OnPrem AI Assistant"

# Create virtual environment and install all dependencies
uv venv
uv pip install -r requirements.txt

# Install the German spaCy model (not in requirements.txt — installed as a wheel)
uv pip install https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl
```

### Step 2 — Start Ollama with the LLM

```bash
ollama pull phi3:mini
ollama serve
```

> If you have more RAM, you can use `mistral:7b-instruct` for better quality answers.

### Step 3 — Generate test data

```bash
uv run python setup_data.py
```

This downloads the German DSGVO Wikipedia article and generates a test audio MP3 using gTTS.

### Step 4 — Run the pipeline

```bash
# Default run (uses data/test_query.mp3)
uv run python pipeline.py

# Run with a specific audio sample
uv run python pipeline.py --audio data/audio_samples/05_hard_multi_entity.mp3
```

### Step 5 — Run evaluations

```bash
# RAG Q&A evaluation (10 questions, saves results to evaluation/qa_results.json)
uv run python evaluation/test_rag.py

# PII redaction demo (8 scenarios)
uv run python evaluation/test_pii.py
```

---

## Model Choices & Why

| Component | Model | Reason |
|-----------|-------|--------|
| **LLM** | `phi3:mini` via Ollama | Smallest model that fits in 8 GB RAM on CPU. Produces coherent German. |
| **Embedding** | `distiluse-base-multilingual-cased-v1` | Listed in task brief as "lightest option". Fast CPU inference, good German coverage. |
| **ASR** | Whisper `base` | Balance between accuracy and speed on CPU. The `tiny` model was too inaccurate for German compound nouns. |
| **NER/PII** | `de_core_news_sm` | Small, fast German spaCy model. Sufficient for PER/ORG/LOC detection in the prototype. |
| **Vector DB** | ChromaDB (ephemeral/in-memory) | Zero-configuration, no server process. Ephemeral mode avoids stale index issues between runs. |

---

## Design Decisions

### Chunking Strategy
We wrote a custom paragraph-aware chunker (`component_b_rag/ingest.py`) instead of using a framework default. It respects paragraph boundaries (`\n\n`) first and falls back to character-count splitting (500 chars, 50 char overlap) only when necessary. 

**Why:** Standard character splitters blindly cut German compound nouns (e.g. `Datenschutz-Grundverordnung`) at chunk boundaries, breaking the semantic unit that the embedding model needs to match against a query.

### No LangChain / LlamaIndex
We implemented the full RAG pipeline from scratch (ingest → embed → store → retrieve → generate) to demonstrate explicit understanding of each step. Frameworks hide these details, which would weaken the thesis presentation.

### FFmpeg Bootstrapping
Whisper requires FFmpeg to decode audio. Instead of relying on a system-level FFmpeg installation (which varies by machine), we ship it via the `imageio-ffmpeg` Python package and monkey-patch `whisper.audio.load_audio` at import time. This ensures the pipeline works on any clean machine without extra setup steps.

### PII — Stateful Entity Counters
The redactor keeps a counter per entity type ([PERSON_1], [PERSON_2], etc.) within a single query, so multi-entity sentences are correctly differentiated in the redaction log. This is important for auditability.

---

## What Works

- Full end-to-end pipeline runs with one command
- Whisper ASR: accurate German transcription on the `base` model
- PII Redaction: correctly masks PER, ORG, LOC entities with stateful counters
- RAG: 8/10 test questions answered correctly
- LLM: generates coherent German answers grounded in retrieved context

## What Doesn't Work / Known Limitations

| Issue | Root Cause | Fix in Production |
|-------|-----------|-------------------|
| Wrong fine amounts (Test 9) | Specific numbers appear deep in document, past chunk boundary | Smaller chunks (150-200 chars) + higher `top_k` retrieval |
| Hallucinated Article 17 content (Test 10) | phi3:mini fills knowledge gaps with invented content | Use `mistral:7b-instruct` or `llama3.1:8b`; add confidence-based fallback |
| EDSA misclassified as LOC not ORG (PII Test 8) | de_core_news_sm not trained on regulatory body names | Add spaCy Entity Ruler with domain-specific patterns |
| ~8-12s LLM latency per query | CPU-only inference on phi3:mini | GPU or quantised model; or Ollama on a dedicated server |
| gTTS audio requires internet | Google TTS is cloud-based | Use a local TTS engine (e.g. Coqui TTS) for fully offline audio generation |

---

## Example: German-Language Prompt & Response

**Input audio text:**
> "Hallo, ich bin Maria Schneider von der Mustermann GmbH in Frankfurt. Was genau ist die Datenschutz-Grundverordnung?"

**After PII Redaction:**
> "Hallo, ich bin [PERSON_1] von der [ORG_1] in [LOC_1]. Was genau ist die Datenschutz-Grundverordnung?"

**LLM Answer (phi3:mini, ~8s on CPU):**
> "Die Datenschutz-Grundverordnung (DSGVO) ist eine Verordnung der Europäischen Union mit dem Ziel, personenbezogene Daten innerhalb der EU zu schützen und den freien Datenverkehr zu fördern. Sie trat am 25. Mai 2018 in Kraft und ersetzt die Datenschutzrichtlinie von 1995."

---

## FastAPI Endpoint (Component A)

Start the standalone LLM API server:

```bash
uv run uvicorn component_a_llm.app:app --host 0.0.0.0 --port 8000
```

`POST /complete` — accepts:
```json
{ "prompt": "Erkläre in einem Satz, was eine Vektor Datenbank ist." }
```

Returns:
```json
{ "answer": "...", "latency_ms": 7825 }
```

Override defaults via environment variables:
- `OLLAMA_BASE_URL` — default: `http://127.0.0.1:11434`
- `OLLAMA_MODEL` — default: `phi3:mini`

---

## Contact

Submission for Miinla GmbH Master's Thesis Assessment.
See `UPDATES.md` for full design log and slide deck notes.
