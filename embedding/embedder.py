# embedding/embedder.py
import numpy as np

# Initialize a pre-trained model (you can choose any model appropriate for your needs)
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')


def get_embeddings(text_list: list) -> np.ndarray:
    """
    Generate embeddings for a list of text strings.
    """
    embeddings = model.encode(text_list)
    return np.array(embeddings)

if __name__ == "__main__":
    samples = ["Sample text one.", "Another sample text."]
    emb = get_embeddings(samples)
    print("Embeddings shape:", emb.shape)
