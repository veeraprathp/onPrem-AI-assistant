# -*- coding: utf-8 -*-
"""
evaluation/generate_audio_samples.py
=====================================
Generates multiple German-language audio samples using gTTS (Google Text-to-Speech).
Each sample represents a different real-world scenario an enterprise user might ask,
and each includes different PII types to stress-test Component D (PII Redaction).

Why gTTS here instead of a real recording?
  - Reproducibility: anyone who clones the repo and runs this gets identical audio.
  - No hardware dependency: works on any machine without a microphone.
  - In production, real user speech would be used via a microphone or call-centre audio.

Run with: uv run python evaluation/generate_audio_samples.py
"""

import os
import sys

# Ensure we can actually import gTTS from the venv
try:
    from gtts import gTTS
except ImportError:
    print("ERROR: gTTS not found. Run: uv pip install gTTS")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Audio sample definitions
# ---------------------------------------------------------------------------
# Each entry has:
#   filename  - saved to data/audio_samples/
#   text      - the German sentence spoken in the audio
#   scenario  - short description for the slide deck
# ---------------------------------------------------------------------------
SAMPLES = [
    {
        "filename": "01_easy_basic_question.mp3",
        "text": "Was ist die Datenschutz-Grundverordnung?",
        "scenario": "EASY — No PII. Simple factual RAG question about DSGVO.",
    },
    {
        "filename": "02_easy_with_person.mp3",
        "text": (
            "Hallo, ich bin Maria Schneider von der Mustermann GmbH in Frankfurt. "
            "Was genau ist die Datenschutz-Grundverordnung?"
        ),
        "scenario": "EASY — Task-brief example. PERSON + ORG + LOC all present.",
    },
    {
        "filename": "03_medium_fine_question.mp3",
        "text": (
            "Mein Name ist Klaus Becker und ich arbeite bei der Bayern Software AG. "
            "Wie hoch ist das maximale Bußgeld bei einem DSGVO-Verstoß?"
        ),
        "scenario": "MEDIUM — PERSON + ORG. Tests fine-amount retrieval (known hard case).",
    },
    {
        "filename": "04_medium_deletion_request.mp3",
        "text": (
            "Ich bin Petra Hoffmann und wohne in München. "
            "Ich möchte, dass meine Daten bei der Acme GmbH gelöscht werden. "
            "Welches Recht habe ich laut DSGVO?"
        ),
        "scenario": "MEDIUM — PERSON + LOC + ORG. Tests Article 17 retrieval (right to erasure).",
    },
    {
        "filename": "05_hard_multi_entity.mp3",
        "text": (
            "Lena Fischer, Datenschutzbeauftragte der SAP SE in Walldorf, "
            "und Thomas Weber von der Allianz AG in München "
            "fragen gemeinsam: Welche Pflichten hat ein Auftragsverarbeiter laut DSGVO?"
        ),
        "scenario": "HARD — 2 PERSONs + 2 ORGs + 2 LOCs. Tests multi-entity redaction under complex syntax.",
    },
    {
        "filename": "06_hard_no_pii.mp3",
        "text": (
            "Welche technischen und organisatorischen Maßnahmen müssen Unternehmen "
            "laut der Datenschutz-Grundverordnung implementieren, "
            "um personenbezogene Daten zu schützen?"
        ),
        "scenario": "HARD — No PII at all. Tests that the redactor leaves clean text untouched.",
    },
]


def generate_all():
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "audio_samples"
    )
    os.makedirs(output_dir, exist_ok=True)

    print(f"Generating {len(SAMPLES)} audio samples into: {output_dir}\n")

    for i, sample in enumerate(SAMPLES, 1):
        out_path = os.path.join(output_dir, sample["filename"])
        print(f"[{i}/{len(SAMPLES)}] {sample['filename']}")
        print(f"  Scenario: {sample['scenario']}")
        print(f"  Text:     {sample['text'][:80]}{'...' if len(sample['text']) > 80 else ''}")

        tts = gTTS(sample["text"], lang="de")
        tts.save(out_path)
        size_kb = os.path.getsize(out_path) // 1024
        print(f"  Saved:    {out_path} ({size_kb} KB)\n")

    print("=" * 60)
    print("Done! You can now run each audio file through the pipeline:")
    print("  python pipeline.py  (uses data/test_query.mp3 by default)")
    print("")
    print("To test a specific sample, change the audio_file variable")
    print("in pipeline.py to: data/audio_samples/03_medium_fine_question.mp3")
    print("=" * 60)


if __name__ == "__main__":
    generate_all()
