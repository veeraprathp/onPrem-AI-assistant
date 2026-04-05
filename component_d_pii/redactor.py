import spacy

# We define the model name globally. The PDF specifies using the base model.
_MODEL_NAME = "de_core_news_sm"
_nlp = None

def get_nlp():
    """
    Lazy loads the spaCy model.
    A common pitfall is loading large NLP models at import time, which slows down
    the module heavily. This ensures it's only loaded when needed.
    """
    global _nlp
    if _nlp is None:
        try:
            print(f"Loading spaCy model: {_MODEL_NAME}...")
            _nlp = spacy.load(_MODEL_NAME)
        except OSError:
            # If the model isn't downloaded, we give a highly specific error to help the user.
            raise OSError(
                f"Model '{_MODEL_NAME}' not found. Please run: "
                f"python -m spacy download {_MODEL_NAME}"
            )
    return _nlp

def redact_pii(text: str) -> str:
    """
    Scans a given string for Personally Identifiable Information (PII) using
    Named Entity Recognition (NER), replacing instances with placeholder tokens.
    
    Why this approach?
    While regular expressions are good for highly predictable formats (like IBANs), 
    identifying random names or companies requires understanding the context of the sentence. 
    spaCy excels at this. We use a dictionary to keep track of counts so that if "Maria" 
    appears twice, she won't arbitrarily become [PERSON_1] and then [PERSON_2].
    
    Expected behaviour:
    "Hallo, ich bin Maria Schneider von der Mustermann GmbH in Frankfurt." ->
    "Hallo, ich bin [PERSON_1] von der [ORG_1] in [LOC_1]."
    """
    nlp = get_nlp()
    doc = nlp(text)
    
    # We only care about these three entity types as per the requirements.
    target_entities = {"PER", "ORG", "LOC"}
    
    # Track the count of each entity type to generate specific tokens (e.g., PERSON_1)
    entity_counts = {"PER": 0, "ORG": 0, "LOC": 0}
    
    # Map a specific entity string (like "Maria Schneider") to its token (like "[PERSON_1]")
    # This ensures consistency across the same text.
    entity_mapping = {}
    
    # We must iterate backwards or reconstruct the string. 
    # Reconstructing tokens is safest to avoid span index collisions.
    redacted_text = text
    
    for ent in doc.ents:
        if ent.label_ in target_entities:
            original_text = ent.text
            
            # If we haven't seen this exact entity string before, map it.
            if original_text not in entity_mapping:
                entity_counts[ent.label_] += 1
                
                # Standardize the label strings for the output format
                if ent.label_ == "PER":
                    token = f"[PERSON_{entity_counts['PER']}]"
                else:
                    token = f"[{ent.label_}_{entity_counts[ent.label_]}]"
                    
                entity_mapping[original_text] = token
            
            # We strictly replace. Note: A simple string replace can over-trigger 
            # if names are substrings of other words, but for this prototype, this is 
            # the cleanest and most readable naive approach.
            redacted_text = redacted_text.replace(original_text, entity_mapping[original_text])
            
    print("\n--- PII Redaction Log ---")
    print(f"Original: {text}")
    print(f"Redacted: {redacted_text}")
    print("-------------------------\n")
    
    return redacted_text

if __name__ == "__main__":
    # Internal test matching the PDF example
    test_str = "Hallo, ich bin Maria Schneider von der Mustermann GmbH in Frankfurt."
    redact_pii(test_str)
