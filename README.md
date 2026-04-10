# On-Prem AI Assistant

**A fully local, end-to-end AI pipeline for German-language enterprise documents**  
*Master's Thesis Assessment Submission (Miinla GmbH)*

⚠️ **Privacy First:** No data leaves your machine. No cloud API keys required.

---

## 🏗️ Architecture Stack

This prototype demonstrates a GDPR-compliant AI assistant bridging four core local components:

1. **Audio to Text:** Multilingual Whisper ASR (`base` model)
2. **Security & Privacy:** spaCy NER-based PII Redaction (`de_core_news_sm`)
3. **Knowledge Retrieval:** ChromaDB RAG Vector Store + `distiluse` Embeddings
4. **Answer Generation:** Ollama API serving `phi3:mini` 

> *Note: By design, all components operate fully locally on standard CPU hardware to prioritize data privacy.*

---

## 🚀 Quick Setup & Usage

### 1. Prerequisites
* Python 3.11+
* [uv package manager](https://github.com/astral-sh/uv) (`pip install uv`)
* [Ollama](https://ollama.com/) running locally

### 2. Installation
```bash
git clone https://github.com/veeraprathp/onPrem-AI-assistant
cd "OnPrem AI Assistant"

# Install dependencies in a virtual environment
uv venv
uv pip install -r requirements.txt

# Install the required German spaCy model
uv pip install https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl
```

### 3. Start the AI Server
In a separate terminal, pull and serve the LLM:
```bash
ollama pull phi3:mini
ollama serve
```

### 4. Prepare Data & Run Pipeline
Generates knowledge base data and executes the full audio-to-text-to-RAG pipeline:
```bash
uv run python setup_data.py
uv run python pipeline.py
```

### 5. Run Evaluations
Run the test scripts to benchmark RAG knowledge retention and PII redaction security:
```bash
uv run python evaluation/test_rag.py
uv run python evaluation/test_pii.py
```

---

## 📬 Contact & Links

**Veera Prathap** — Dynamic AI Engineer
- **Email:** veeraprathap06122001@gmail.com
- **LinkedIn:** [linkedin.com/in/veera6](https://linkedin.com/in/veera6)
- **GitHub:** [github.com/veeraprathp](https://github.com/veeraprathp)
