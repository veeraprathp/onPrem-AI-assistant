import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any

# We use an ephemeral ChromaDB client right now. This runs purely in memory, 
# ensuring no junk artifacts remain across test runs. For production, we would
# use chromadb.PersistentClient(path="./chroma_db").
_client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
_COLLECTION_NAME = "miinla_thesis_docs"

def init_collection():
    """
    Gets or creates the Chroma collection.
    We use it to store our document chunk embeddings.
    """
    return _client.get_or_create_collection(name=_COLLECTION_NAME)

def store_documents(chunks: List[str], embeddings: List[List[float]]) -> None:
    """
    Inserts chunks and their corresponding embeddings into the vector database.
    """
    if not chunks or not embeddings:
        return
        
    collection = init_collection()
    
    # We must provide unique IDs for each chunk in Chroma.
    # A simple enumerated format suffices for this prototype.
    ids = [f"doc_chunk_{i}" for i in range(len(chunks))]
    
    # Chroma requires metadata to be either dicts mapping to strings, ints, or floats.
    metadatas = [{"chunk_index": i} for i in range(len(chunks))]
    
    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )
    print(f"Successfully stored {len(chunks)} vectors in ChromaDB.")

def retrieve(query_embedding: List[float], top_k: int = 3) -> List[str]:
    """
    Queries the database using the query's vector embedding and returns the raw 
    text chunks of the top_k most similar results.
    """
    collection = init_collection()
    
    # If the database is empty, return early to prevent errors
    if collection.count() == 0:
        print("Warning: Collection is empty. Returning no chunks.")
        return []
        
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    # Results is a dict of lists of lists. We grab the first index since we 
    # only supplied one query embedding.
    retrieved_documents = results.get("documents")
    if retrieved_documents and len(retrieved_documents) > 0:
        return retrieved_documents[0]
    return []
