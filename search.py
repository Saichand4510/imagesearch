import pickle
import numpy as np
from model import get_image_embedding
from sklearn.metrics.pairwise import cosine_similarity

# Load embeddings
with open("embeddings.pkl", "rb") as f:
    data = pickle.load(f)

catalog_embeddings = np.vstack(data["embeddings"])
image_paths = data["paths"]

# def search_similar(query_image, top_k=5):
#     query_emb = get_image_embedding(query_image)
    
#     sims = cosine_similarity(query_emb, catalog_embeddings)[0]
    
#     top_indices = sims.argsort()[-top_k:][::-1]
    
#     results = [(image_paths[i], sims[i]) for i in top_indices]
    
#     return results

from model import get_image_embedding, get_text_embedding

def search_similar(query_image, query_text=None, top_k=5):
    image_emb = get_image_embedding(query_image)

    if query_text:
        text_emb = get_text_embedding(query_text)
        
        # 🔥 Combine both (weighted)
        final_query = 0.7 * image_emb + 0.3 * text_emb
    else:
        final_query = image_emb

    sims = cosine_similarity(final_query, catalog_embeddings)[0]

    top_indices = sims.argsort()[-top_k:][::-1]

    results = [(image_paths[i], sims[i]) for i in top_indices]

    return results