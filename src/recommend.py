# recommend.py
"""
Functions:
 - load_index()
 - recommend_similar_by_product(product_id, top_k=10)
 - recommend_for_product_hybrid(product_id, top_k=10, alpha=0.7)  # alpha=embedding weight
 - recommend_for_text_query(query_text, top_k=10)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss

DATA_DIR = Path("data")
EMB_OUT = DATA_DIR / "embeddings.npy"
META_OUT = DATA_DIR / "meta.csv"
IDX_OUT = DATA_DIR / "faiss.index"
IDMAP_OUT = DATA_DIR / "id_map.npy"
MODEL_NAME = "all-MiniLM-L6-v2"

# Load once
_meta = None
_emb = None
_index = None
_id_map = None
_model = None

def load_meta():
    global _meta
    if _meta is None:
        _meta = pd.read_csv(META_OUT)
    return _meta

def load_embeddings():
    global _emb
    if _emb is None:
        _emb = np.load(EMB_OUT)
    return _emb

def load_id_map():
    global _id_map
    if _id_map is None:
        _id_map = np.load(IDMAP_OUT, allow_pickle=True)
    return _id_map

def load_faiss_index():
    global _index
    if _index is None:
        _index = faiss.read_index(str(IDX_OUT))
    return _index

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def _get_idx_for_product(product_id):
    id_map = load_id_map()
    # id_map is array of strings, product_id as string
    try:
        idx = int(np.where(id_map == str(product_id))[0][0])
        return idx
    except Exception:
        return None

def recommend_similar_by_product(product_id, top_k=10, include_score=True):
    """
    Content-only recommendations using FAISS (cosine on normalized embeddings).
    Returns list of (product_id, score)
    """
    idx = _get_idx_for_product(product_id)
    if idx is None:
        return []
    index = load_faiss_index()
    emb = load_embeddings()
    # vector to search: normalized emb
    q = emb[idx].reshape(1, -1).astype('float32')
    # already normalized in build_faiss.py
    D, I = index.search(q, top_k + 1)  # +1 to skip itself
    results = []
    id_map = load_id_map()
    for dist, i in zip(D[0], I[0]):
        pid = id_map[i]
        if str(pid) == str(product_id):
            # skip self
            continue
        score = float(dist)
        results.append((str(pid), score))
        if len(results) >= top_k:
            break
    return results

def recommend_for_text_query(query_text, top_k=10):
    """
    Embed query and search FAISS
    """
    model = get_model()
    qvec = model.encode([query_text], convert_to_numpy=True)
    # normalize
    qvec = qvec.astype('float32')
    # L2 normalize
    qvec = qvec / np.linalg.norm(qvec, axis=1, keepdims=True)
    index = load_faiss_index()
    D, I = index.search(qvec, top_k)
    id_map = load_id_map()
    return [(str(id_map[i]), float(D[0][j])) for j, i in enumerate(I[0])]

def _normalize_scores(arr):
    arr = np.array(arr, dtype=float)
    if arr.max() == arr.min():
        return np.zeros_like(arr)
    return (arr - arr.min()) / (arr.max() - arr.min())

def recommend_for_product_hybrid(product_id, top_k=10, alpha=0.7, include_metadata=True):
    """
    Hybrid ranking: score = alpha * embedding_score + (1-alpha) * side_info_score
    Side-info uses rating and price similarity (simple ideas)
    Returns list of dicts with product metadata and score
    """
    meta = load_meta()
    emb = load_embeddings()
    id_map = load_id_map()
    idx = _get_idx_for_product(product_id)
    if idx is None:
        return []

    # STEP 1: candidate generation using FAISS (top 200)
    index = load_faiss_index()
    D, I = index.search(emb[idx:idx+1], 201)  # include some extra
    cand_idxs = [int(i) for i in I[0] if int(i) != idx]
    cand_idxs = cand_idxs[:200]  # limit

    # embedding similarity: D are inner products on normalized -> cosine in [-1,1]
    emb_scores = np.array([float(np.dot(emb[idx], emb[c])) for c in cand_idxs], dtype=float)
    emb_scores_norm = _normalize_scores(emb_scores)

    # side-info: combine rating similarity and price similarity
    meta_idx = meta.reset_index(drop=True)
    # build helper arrays
    ratings = meta_idx['rating'].fillna(0).astype(float).values
    prices = meta_idx['discounted_price'].fillna(np.nan).values

    base_rating = ratings[idx] if not np.isnan(ratings[idx]) else 0.0
    base_price = prices[idx] if not np.isnan(prices[idx]) else np.nan

    # rating similarity as absolute difference -> higher when close to base_rating
    cand_ratings = np.array([ratings[c] if not np.isnan(ratings[c]) else 0.0 for c in cand_idxs], dtype=float)
    rating_sim = 1.0 - np.abs(cand_ratings - base_rating) / (5.0)  # in ~[0,1]
    rating_sim = np.clip(rating_sim, 0.0, 1.0)

    # price similarity: closer price -> higher score. if base price missing, give neutral 0.5
    cand_prices = np.array([prices[c] if not np.isnan(prices[c]) else np.nan for c in cand_idxs], dtype=float)
    if np.isnan(base_price):
        price_sim = np.ones_like(cand_prices) * 0.5
    else:
        # compute relative difference and convert to similarity
        # avoid division by zero: add small eps
        eps = 1e-6
        rel_diff = np.abs(cand_prices - base_price) / (base_price + eps)
        # map relative difference to similarity via exponential decay
        price_sim = np.exp(-3 * np.nan_to_num(rel_diff, nan=1.0))
    # fill nan (when cand price is nan) with median
    price_sim = np.nan_to_num(price_sim, nan=np.nanmedian(price_sim))

    # combine side info (weights)
    side_scores = 0.6 * rating_sim + 0.4 * price_sim
    side_scores_norm = _normalize_scores(side_scores)

    # final hybrid score
    final_scores = alpha * emb_scores_norm + (1.0 - alpha) * side_scores_norm
    order = np.argsort(-final_scores)

    results = []
    for o in order[:top_k]:
        cidx = cand_idxs[o]
        pid = str(id_map[cidx])
        score = float(final_scores[o])
        row = meta_idx.iloc[cidx].to_dict()
        row.update({'product_id': pid, 'score': score})
        results.append(row)
    return results

if __name__ == "__main__":
    # quick demo when run directly
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--product_id', type=str, required=True)
    parser.add_argument('--k', type=int, default=10)
    args = parser.parse_args()
    res = recommend_for_product_hybrid(args.product_id, top_k=args.k)
    for r in res:
        print(r['product_id'], r.get('product_name','')[:60], "score:", r['score'])
