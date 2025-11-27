# build_embeddings.py
"""
Loads data from data/amazon_clean.csv, computes text embeddings using sentence-transformers,
and writes:
 - data/embeddings.npy         (float32, shape [n_items, dim])
 - data/meta.csv               (product_id, product_name, rating, price, img_link, product_link, etc.)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os

DATA_DIR = Path("data")
CLEAN = DATA_DIR / "amazon_clean.csv"
EMB_OUT = DATA_DIR / "embeddings.npy"
META_OUT = DATA_DIR / "meta.csv"

# Choose model: 'all-MiniLM-L6-v2' for speed; 'all-mpnet-base-v2' for better quality
MODEL_NAME = "all-MiniLM-L6-v2"

def main(model_name=MODEL_NAME, batch_size=64):
    print("Loading cleaned data:", CLEAN)
    df = pd.read_csv(CLEAN)
    texts = df['combined_text'].fillna("").astype(str).tolist()
    print("Num items:", len(texts))
    print("Loading model:", model_name)
    model = SentenceTransformer(model_name)
    # encode in batches for memory safety
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True)
    print("Embeddings shape:", embeddings.shape)
    # Save embeddings (float32)
    np.save(EMB_OUT, embeddings.astype('float32'))
    # Save meta
    df.to_csv(META_OUT, index=False)
    print("Saved embeddings to", EMB_OUT)
    print("Saved metadata to", META_OUT)

if __name__ == "__main__":
    main()
