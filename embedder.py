from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

EMBEDDING_MODEL = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def build_faiss_index(chunks, index_path="faiss_index/index.faiss"):
    """Builds and saves a FAISS index."""
    embeddings = EMBEDDING_MODEL.encode(chunks)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))
    
    os.makedirs("faiss_index", exist_ok=True)
    faiss.write_index(index, index_path)
    pickle.dump(chunks, open("faiss_index/chunks.pkl", "wb"))
    return index

def load_faiss_index(index_path="faiss_index/index.faiss"):
    index = faiss.read_index(index_path)
    chunks = pickle.load(open("faiss_index/chunks.pkl", "rb"))
    return index, chunks

def search_similar(query, index, chunks, top_k=3):
    """Retrieves most similar chunks for a query."""
    query_embedding = EMBEDDING_MODEL.encode([query])
    distances, indices = index.search(query_embedding, top_k)
    results = [chunks[i] for i in indices[0]]
    return results
