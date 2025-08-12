import faiss
import numpy as np

def safe_normalize(embeddings: np.ndarray) -> np.ndarray:
    """
    Safely normalize an array of embeddings so that each embedding becomes a unit vector.
    This function avoids division by zero by setting zero norms to a small epsilon.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8  # Prevent division by zero
    return embeddings / norms

class VectorSearchEngine:
    def __init__(self, dimension: int):
        # We'll use an inner product index; with normalized vectors, 
        # the inner product is equivalent to cosine similarity.
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []
    
    def build_index(self, embeddings: np.ndarray, documents: list):
        # Normalize the document embeddings to unit vectors using safe_normalize.
        normalized_embeddings = safe_normalize(embeddings)
        self.index.add(normalized_embeddings.astype("float32"))
        self.documents = documents
    
    def search(self, query_embedding: np.ndarray, k: int = 5):
        # Normalize the query embedding.
        normalized_query = safe_normalize(query_embedding)
        distances, indices = self.index.search(normalized_query.astype("float32"), k)
        return distances, indices
