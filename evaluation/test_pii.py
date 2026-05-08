# -*- coding: utf-8 -*-
"""
evaluation/test_pii.py — Standalone PII Redaction Demo
=======================================================
Run this directly to see the PII redactor at work across a variety of
German-language sentences — from simple single-name queries to complex
multi-entity requests that stress-test the spaCy NER model.

This is intentionally self-contained: it doesn't need Ollama or the RAG DB.
Just run: python evaluation/test_pii.py
"""

import os
import sys

# Ensure we can import from the project root regardless of where we run from
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from component_d_pii.redactor import redact_pii

# --------------------------------------------------------------------------
# Our 8 test cases, grouped by difficulty/type.
# The "label" field is for our slide deck: it tells us what we're testing.
# --------------------------------------------------------------------------
TEST_CASES = [
    {
        "label": "EASY — Task example (exact match from task brief)",
        "input": "Hallo, ich bin Maria Schneider von der Mustermann GmbH in Frankfurt.",
    },
    {
        "label": "EASY — Single person name",
        "input": "Hans Müller hat heute einen Termin beantragt.",
    },
    {
        "label": "EASY — Single organisation",
        "input": "Die Siemens AG hat neue Datenschutzrichtlinien veröffentlicht.",
    },
    {
        "label": "MEDIUM — Multiple persons + location in one sentence",
        "input": (
            "Lena Fischer und Thomas Bauer treffen sich nächste Woche in Berlin "
            "um die neuen Verträge zu unterzeichnen."
        ),
    },
    {
        "label": "MEDIUM — Business context with PII embedded in a question",
        "input": (
            "Kann ich, Klaus Zimmermann von der Bosch GmbH in Stuttgart, "
            "eine Auskunft über meine gespeicherten Daten erhalten?"
        ),
    },
    {
        "label": "MEDIUM — Email-style request mentioning a company and city",
        "input": (
            "Sehr geehrte Damen und Herren, ich bin Petra Kohl und arbeite bei "
            "der Volkswagen AG in Wolfsburg. Ich möchte meine Daten löschen lassen."
        ),
    },
    {
        "label": "HARD — Short query (spaCy may miss single first names without context)",
        "input": "Was darf Anna noch fragen?",
    },
    {
        "label": "HARD — Compound location + ambiguous ORG (spaCy may not catch all)",
        "input": (
            "Der Europäische Datenschutzausschuss (EDSA) in Brüssel hat "
            "neue Leitlinien für die Verarbeitung von Gesundheitsdaten herausgegeben."
        ),
    },
]


def run_pii_demo():
    print("=" * 65)
    print("PII REDACTION DEMO — 8 Test Scenarios")
    print("Model: de_core_news_sm (German spaCy NER)")
    print("=" * 65)

    pass_count = 0
    for i, case in enumerate(TEST_CASES, 1):
        print(f"\n[Test {i:02d}] {case['label']}")
        print(f"  Input:    {case['input']}")

        try:
            result = redact_pii(case["input"])
            print(f"  Redacted: {result}")

            # A simple heuristic "pass": if the output changed, something was redacted.
            changed = result != case["input"]
            status = "[PASS] REDACTED" if changed else "[WARN] NO CHANGE (possible miss)"
            print(f"  Status:   {status}")
            if changed:
                pass_count += 1
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "=" * 65)
    print(f"Summary: {pass_count}/{len(TEST_CASES)} tests produced redaction.")
    print("Review [WARN] cases above for your slide deck's honest failure analysis.")
    print("=" * 65)


if __name__ == "__main__":
    run_pii_demo()
