from typing import List
from sentence_transformers import SentenceTransformer

# We instantiate the model globally so it acts as a singleton within this module.
# sentence-transformers/distiluse-base-multilingual-cased-v1 is chosen because it is 
# the lightest multilingual option
_MODEL_NAME = "sentence-transformers/distiluse-base-multilingual-cased-v1"
_model = None

def get_model() -> SentenceTransformer:
    """Lazy load the embedding model to save memory until it's actually needed."""
    global _model
    if _model is None:
        print(f"Loading embedding model: {_MODEL_NAME}...")
        _model = SentenceTransformer(_MODEL_NAME)
    return _model

def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Converts a list of text strings into dense vector representations.
    Returns a list of float arrays representing the embeddings.
    """
    model = get_model()
    # By default, encode() returns numpy arrays. We convert them to standard 
    # Python float lists for broader compatibility with DBs like Chroma.
    embeddings = model.encode(texts, show_progress_bar=False)
    return [embedding.tolist() for embedding in embeddings]

def embed_query(query: str) -> List[float]:
    """
    Embeds a single query string for retrieval.
    """
    model = get_model()
    embedding = model.encode(query, show_progress_bar=False)
    return embedding.tolist()
