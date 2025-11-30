# Product-Recommendation-System-for-E-commerce

A compact content-based **Product Recommendation System** built with:

- **Sentence-BERT** embeddings (sentence-transformers)
- **FAISS** for fast vector search
- Simple **hybrid ranking** (embedding similarity + rating + price)
- **Streamlit** interactive demo (searchable product UI)
- Scripts for preprocessing, embedding, indexing, and serving

---

## Project Structure
```

Product_Recommendation_System_for_E-commerce/
│── requirements.txt
│ ── README.md
│
├── data/
│   ├── raw/amazon.csv # original raw CSV (you must place it here)
│   ├── amazon_clean.csv # cleaned output
│   ├── meta.csv # meta saved by build_embeddings.py
│   ├── embeddings.npy # item embeddings 
│   ├── faiss.index # FAISS index binary
│   └── id_map.npy # ordered array of product_id strings
│
└── src/
    ├── preprocess.py
    ├── build_embeddings.py
    ├── build_faiss.py
    ├── recommend.py
    └── streamlit_app.py

```

---

## Quick Summary of Scripts

- **`src/preprocess.py`**  
  Cleans `data/raw/amazon.csv` and writes `data/amazon_clean.csv`. Normalizes prices/ratings, builds `combined_text` for embeddings.

- **`src/build_embeddings.py`**  
  Loads `amazon_clean.csv`, computes SBERT embeddings, writes `data/embeddings.npy` and `data/meta.csv`. Default model: `all-MiniLM-L6-v2`.

- **`src/build_faiss.py`**  
  Loads embeddings, normalizes them, builds FAISS `IndexFlatIP` (cosine via normalized inner-product), and writes `data/faiss.index` + `data/id_map.npy`.

- **`src/recommend.py`**  
  Helper functions:
  - `recommend_similar_by_product(product_id, top_k)` — content-based via FAISS
  - `recommend_for_product_hybrid(product_id, top_k, alpha)` — hybrid score combining embedding similarity with rating & price similarity
  - `recommend_for_text_query(query_text, top_k)` — embed & search

- **`src/streamlit_app.py`**  
  Streamlit demo: searchable product selection, content-based vs hybrid recommendations, cached image loader, safer rendering.

---

## Requirements

**Python 3.9+** recommended.

Install dependencies:

```bash
python -m venv venv
# macOS / Linux
source venv/bin/activate
# Windows (PowerShell)
venv\Scripts\Activate.ps1

pip install -r requirements.txt

```
requirements.txt should contain (example):
```
pandas
numpy
scikit-learn
sentence-transformers
faiss-cpu
streamlit
tqdm
requests

```

If you want faster/better embeddings and have GPU, install torch with CUDA and the proper sentence-transformers requirements.


---

## Workflow 

### Place your raw CSV

Put your original file at:

```bash
data/raw/amazon.csv
```

### Preprocess

```bash
python src/preprocess.py
```

Output:

```bash
data/amazon_clean.csv
```

### Build embeddings (downloads model from internet)

```bash
python src/build_embeddings.py
```

Outputs:

```bash
data/embeddings.npy
data/meta.csv
```

Tip: Change MODEL_NAME inside build_embeddings.py to use another SBERT model (e.g. all-mpnet-base-v2).

### Build FAISS index

```bash
python src/build_faiss.py
```

Outputs:

```bash
data/faiss.index
data/id_map.npy
```

### Run Streamlit demo

```bash
streamlit run src/streamlit_app.py
```

Open the displayed URL (usually http://localhost:8501).

---

## Quick CLI test
You can call the recommender from the command line:

```bash
python src/recommend.py --product_id B07JW9H4J1 --k 10
```

(That script prints hybrid recommendations in the console.)

---


## Notes / Troubleshooting

### No user IDs?

This dataset contains only product metadata (titles, descriptions, reviews).
Therefore, the system uses content-based recommendations, not collaborative filtering.

### Large Embeddings / Memory

If you have a huge dataset, building SBERT embeddings may consume memory.
To avoid this:
    - lower the batch_size inside build_embeddings.py
    - or use the lightweight model all-MiniLM-L6-v2 (default)

### FAISS Installation

If FAISS doesn’t install:

```bash
pip install faiss-cpu
```

For GPU systems:

```bash
pip install faiss-gpu
```

### Streamlit Image Warnings

These warnings are automatically handled in streamlit_app.py:
   
   - **`use_column_width `** → Streamlit replaced it with **`use_container_width`**, and the app already uses the new parameter.
   
   - **`st.image(None)`** → The app includes a safe image loader to prevent this.

You don’t have to change anything.

### Search Performance

The app currently uses Python’s built-in **`difflib`** for fuzzy matching.
It works fine, but if your catalog becomes large, you can optionally install:


```bash
pip install rapidfuzz
```

and replace the fuzzy search line — but this is optional and not required for your project.

---

## Evaluation (suggested)
  - Because we don’t have user interactions in this repo, evaluate qualitatively:

  - Manual inspection: sample items and check top-10 neighbors.

  - A/B: if integrated with traffic later, measure CTR / conversion vs baseline (popularity).

  - Offline (when you have interactions): Precision@K, Recall@K, NDCG@K using leave-one-out or time-split.

---

## Extensions / Next steps
  - Add collaborative filtering when you have user logs (implicit feedback).

  - Replace simple hybrid with a learned ranker (train on interactions).

  - Use approximate FAISS indices (HNSW / IVF) for scalability.

  - Add product thumbnails as local assets for faster UI.

  - Add a FastAPI backend to serve recommendations as JSON for production.

---

## Dataset used
- Kaggle Amazon Dataset  (https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset) 

---
