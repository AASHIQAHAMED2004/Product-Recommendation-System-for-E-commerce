# build_faiss.py
"""
Builds / loads FAISS index from data/embeddings.npy and saves:
 - data/faiss.index
 - data/id_map.npy  (array of product_ids aligned with embeddings)
"""

import faiss
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
EMB_OUT = DATA_DIR / "embeddings.npy"
META_OUT = DATA_DIR / "meta.csv"
IDX_OUT = DATA_DIR / "faiss.index"
IDMAP_OUT = DATA_DIR / "id_map.npy"

def main():
    emb = np.load(EMB_OUT)  # shape (n, d), float32
    print("Loaded embeddings:", emb.shape)
    meta = pd.read_csv(META_OUT)
    if len(meta) != emb.shape[0]:
        raise ValueError("meta.csv rows != embeddings rows")
    # normalize embeddings for cosine similarity (faiss inner product on normalized vectors -> cosine)
    faiss.normalize_L2(emb)
    d = emb.shape[1]
    n = emb.shape[0]
    # Use IndexFlatIP for inner-product search on normalized vectors -> cosine
    index = faiss.IndexFlatIP(d)
    index.add(emb)
    print("FAISS index built. n_indexed =", index.ntotal)
    faiss.write_index(index, str(IDX_OUT))
    print("Saved FAISS index to", IDX_OUT)
    # save id map (product_id column)
    id_map = meta['product_id'].astype(str).values
    np.save(IDMAP_OUT, id_map)
    print("Saved id map to", IDMAP_OUT)

if __name__ == "__main__":
    main()
