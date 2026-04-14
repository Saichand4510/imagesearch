import os
import pickle
from model import get_image_embedding

catalog_path = "catalog/"
embeddings = []
image_paths = []

for img_name in os.listdir(catalog_path):
    path = os.path.join(catalog_path, img_name)
    
    emb = get_image_embedding(path)
    
    embeddings.append(emb)
    image_paths.append(path)

data = {
    "embeddings": embeddings,
    "paths": image_paths
}

with open("embeddings.pkl", "wb") as f:
    pickle.dump(data, f)

print("Embeddings saved!")