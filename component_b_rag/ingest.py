import os
import re
from typing import List

def load_document(filepath: str) -> str:
    """
    Loads a plain text document.
    We assume UTF-8 encoding which is standard for downloaded text data.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Document not found at {filepath}")
    
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Splits the document into smaller chunks for the vector database.
    
    Why this approach?
    Rather than using a heavy LangChain text splitter, we use a simple regex-assisted 
    character splitter. German often contains long, complex compound nouns 
    (e.g., "Datenschutz-Grundverordnung") and nested clause structures. 
    A pure character split might break a crucial word in half.
    
    We first split lightly by paragraphs/newlines, then combine them sequentially 
    until we hit the chunk_size limit, preserving the overlap.
    """
    # Clean up excessive newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    paragraphs = text.split('\n\n')
    
    chunks = []
    current_chunk = ""
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        # If adding this paragraph exceeds our size, we save the current chunk
        # and start a new one, carrying over the last 'overlap' characters.
        if len(current_chunk) + len(para) > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            # For the overlap, we take the last `overlap` characters of the previous chunk
            # and try to start at the nearest space to avoid breaking a word.
            overlap_text = current_chunk[-overlap:] if len(current_chunk) > overlap else current_chunk
            space_idx = overlap_text.find(" ")
            if space_idx != -1:
                overlap_text = overlap_text[space_idx+1:]
            
            current_chunk = overlap_text + " " + para
        else:
            current_chunk += " " + para if current_chunk else para
            
    # Add the final trailing chunk if it exists
    if current_chunk:
        chunks.append(current_chunk.strip())
        
    return chunks

# Quick local test if run directly
if __name__ == "__main__":
    doc = load_document("../data/dsgvo_wikipedia.txt")
    doc_chunks = chunk_text(doc)
    print(f"Created {len(doc_chunks)} chunks from the document.")
