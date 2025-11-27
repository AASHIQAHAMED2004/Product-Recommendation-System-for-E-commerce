# # streamlit_app.py
# """
# Streamlit demo:
#  - Load meta.csv
#  - Let user pick a product (selectbox) or paste a product_id
#  - Show content-based similar items and hybrid-sorted items side-by-side
# """

# import streamlit as st
# import pandas as pd
# from recommend import recommend_similar_by_product, recommend_for_product_hybrid, load_meta, load_id_map
# from pathlib import Path
# from PIL import Image
# import requests
# from io import BytesIO

# st.set_page_config(layout="wide", page_title="Product Recommender Demo")

# st.title("Product Recommendation Demo (Content-based + Hybrid)")

# # Load meta
# meta = load_meta()
# meta_short = meta[['product_id','product_name','discounted_price','rating','img_link']].fillna('')

# # Sidebar input
# st.sidebar.header("Query")
# product_choice = st.sidebar.selectbox("Choose product (by name)", meta_short['product_name'].iloc[:1000].tolist())  # limit for speed
# product_id = meta_short[meta_short['product_name'] == product_choice]['product_id'].values[0]

# k = st.sidebar.slider("Top K", 5, 20, 10)
# alpha = st.sidebar.slider("Embedding weight (alpha)", 0.0, 1.0, 0.7)

# st.write("### Query product")
# qrow = meta[meta['product_id'] == product_id].iloc[0]
# cols = st.columns([1,4])
# with cols[0]:
#     if qrow.get('img_link'):
#         try:
#             response = requests.get(qrow['img_link'], timeout=4)
#             img = Image.open(BytesIO(response.content)).convert("RGB")
#             st.image(img, use_column_width=True)
#         except Exception:
#             st.write("No image")
# with cols[1]:
#     st.subheader(qrow.get('product_name',''))
#     st.markdown(f"**Price:** {qrow.get('discounted_price')} — **Rating:** {qrow.get('rating')}")

# # Get recommendations
# with st.spinner("Getting recommendations..."):
#     content_recs = recommend_similar_by_product(product_id, top_k=k)
#     hybrid_recs = recommend_for_product_hybrid(product_id, top_k=k, alpha=alpha)

# # Show side-by-side
# st.write("## Recommendations")
# col1, col2 = st.columns(2)

# def show_recs(cols, recs, title):
#     st.subheader(title)
#     for r in recs:
#         pid = r[0] if isinstance(r, tuple) else r.get('product_id')
#         # get metadata
#         row = meta[meta['product_id'] == str(pid)].iloc[0]
#         st.markdown(f"**{row['product_name']}**")
#         cols2 = st.columns([1,4])
#         with cols2[0]:
#             if row.get('img_link'):
#                 try:
#                     resp = requests.get(row['img_link'], timeout=4)
#                     img = Image.open(BytesIO(resp.content)).convert("RGB")
#                     st.image(img, width=80)
#                 except Exception:
#                     st.write("")
#         with cols2[1]:
#             st.write(f"Price: {row.get('discounted_price')}, Rating: {row.get('rating')}")
#             if isinstance(r, tuple):
#                 st.write(f"Sim score: {r[1]:.3f}")
#             else:
#                 st.write(f"Hybrid score: {r.get('score', 0):.3f}")
#         st.markdown("---")

# with col1:
#     show_recs(col1, content_recs, "Content-based (embedding)")

# with col2:
#     show_recs(col2, hybrid_recs, "Hybrid (embedding + rating + price)")

# streamlit_app.py — Fully patched improved UI (safe image handling + modern Streamlit cache)
import streamlit as st
import pandas as pd
from recommend import recommend_similar_by_product, recommend_for_product_hybrid, load_meta
from pathlib import Path
from PIL import Image
import requests
from io import BytesIO
import difflib
import html

st.set_page_config(layout="wide", page_title="Product Recommender ")

# Small CSS tweaks for nicer cards
st.markdown(
    """
    <style>
    .product-card {
        background-color: #0f1720;
        padding: 12px;
        border-radius: 10px;
        margin-bottom: 12px;
    }
    .product-title {
        font-size: 18px;
        font-weight: 700;
        margin-bottom: 4px;
    }
    .small-muted { color: #9aa0a6; font-size: 13px; }
    .badge {
        display:inline-block;
        padding:6px 8px;
        border-radius:8px;
        font-weight:600;
        margin-right:6px;
        font-size:13px;
    }
    .price { background:#062f2d; color:#8cffd6; }
    .rating { background:#2b2b2b; color:#ffd166; }
    .score { background:#1b2152; color:#a8c0ff; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Product Recommendation ")
st.write("Search for a product by typing its name (partial OK) or paste a product_id. Press Enter or click a suggestion.")

# -------------------------
# CACHING HELPERS
# -------------------------
@st.cache_data(ttl=600)
def _load_meta_cached():
    """
    Wraps recommend.load_meta() and caches the DataFrame for a short time.
    """
    df = load_meta()
    df['product_name'] = df['product_name'].fillna('').astype(str)
    # ensure product_id is string
    df['product_id'] = df['product_id'].astype(str)
    return df

@st.cache_data(ttl=3600)
def get_image_cached(url: str):
    """
    Fetch image from URL and cache the PIL image (or return None on any failure).
    Use a short TTL to avoid stale downloads but still speed up repeated loads.
    """
    if not url or not isinstance(url, str) or url.strip() == "":
        return None
    try:
        resp = requests.get(url, timeout=5)
        if resp.status_code != 200:
            return None
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        return img
    except Exception:
        return None

# -------------------------
# LOAD META
# -------------------------
meta = _load_meta_cached()
product_names = meta['product_name'].tolist()
product_ids = meta['product_id'].tolist()

# -------------------------
# SIDEBAR CONTROLS
# -------------------------
with st.sidebar:
    st.header("Query")
    query_text = st.text_input("Type product name or product_id", value="")
    st.write("Tip: type part of the name (e.g. `boAt Deuce`) or paste `B08HDJ86NZ`")
    top_k = st.slider("Top K", 5, 20, 10)
    alpha = st.slider("Embedding weight (alpha)", 0.0, 1.0, 0.7)
    st.markdown("---")
    st.write("Quick picks (first 12 products):")
    preview = product_names[:12]
    for p in preview:
        st.markdown(f"- {p}")

# -------------------------
# SEARCH / SUGGESTION HELPERS
# -------------------------
def find_exact_product_by_id(pid: str):
    res = meta[meta['product_id'] == str(pid)]
    if not res.empty:
        return res.iloc[0]
    return None

def fuzzy_suggestions(q: str, n: int = 10, cutoff: float = 0.4):
    """
    First try substring matches (fast), then fallback to difflib fuzzy matches.
    """
    if not q or q.strip() == "":
        return []
    q = q.strip()
    # substring matches are often the most useful for product names
    substr_matches = [name for name in product_names if q.lower() in name.lower()]
    if substr_matches:
        return substr_matches[:n]
    # difflib fallback
    matches = difflib.get_close_matches(q, product_names, n=n, cutoff=cutoff)
    return matches

# -------------------------
# DETERMINE CHOSEN PRODUCT
# -------------------------
chosen_row = None
chosen_pid = None

if query_text:
    # Try exact product_id lookup first (quick)
    if len(query_text) <= 40 and any(c.isalnum() for c in query_text):
        r = find_exact_product_by_id(query_text)
        if r is not None:
            chosen_row = r
            chosen_pid = str(r['product_id'])

    # If not found by id, attempt fuzzy suggestions for names
    if chosen_row is None:
        suggestions = fuzzy_suggestions(query_text, n=30, cutoff=0.35)
        if len(suggestions) == 0:
            st.warning("No close matches found. Try a simpler query or paste a product_id.")
        else:
            sel = st.selectbox("Did you mean:", options=suggestions, index=0)
            if sel:
                sel_row = meta[meta['product_name'] == sel].iloc[0]
                chosen_row = sel_row
                chosen_pid = str(sel_row['product_id'])
else:
    # No query: allow exploration by choosing from the first 1000 products (fast)
    sample_names = product_names[:1000] if len(product_names) > 1000 else product_names
    sel_name = st.selectbox("Or choose from first 1000 products (for exploration)", options=sample_names)
    sel_row = meta[meta['product_name'] == sel_name].iloc[0]
    chosen_row = sel_row
    chosen_pid = str(sel_row['product_id'])

if chosen_row is None:
    st.stop()

# -------------------------
# SHOW QUERY PRODUCT CARD
# -------------------------
st.markdown("### Query product")
qcol1, qcol2 = st.columns([1, 3])
with qcol1:
    img_url = chosen_row.get('img_link', '')
    img_obj = get_image_cached(img_url)
    if img_obj is not None:
        st.image(img_obj, use_container_width=True)
    else:
        # simple placeholder block to keep layout stable
        st.markdown("<div style='width:100%;height:180px;background:#111;border-radius:8px;display:flex;align-items:center;justify-content:center;color:#888;'>No image available</div>", unsafe_allow_html=True)

with qcol2:
    st.markdown(f"<div class='product-title'>{html.escape(chosen_row.get('product_name',''))}</div>", unsafe_allow_html=True)
    price = chosen_row.get('discounted_price', "")
    rating = chosen_row.get('rating', "")
    st.markdown(f"<span class='badge price'>Price: {price}</span> <span class='badge rating'>Rating: {rating}</span>", unsafe_allow_html=True)
    if chosen_row.get('category'):
        st.markdown(f"<div class='small-muted'>Category: {html.escape(chosen_row.get('category',''))}</div>", unsafe_allow_html=True)
    st.markdown("---")

# -------------------------
# GET RECOMMENDATIONS (spinner)
# -------------------------
with st.spinner("Computing recommendations..."):
    content_recs = recommend_similar_by_product(chosen_pid, top_k=top_k)
    hybrid_recs = recommend_for_product_hybrid(chosen_pid, top_k=top_k, alpha=alpha)

# -------------------------
# RENDER RESULT CARD
# -------------------------
def render_result(item, meta_df):
    """
    item can be:
      - tuple (product_id, score) for content_recs
      - dict (metadata + score) for hybrid_recs
    """
    if isinstance(item, tuple):
        pid, score = item
        row = meta_df[meta_df['product_id'] == str(pid)].iloc[0]
        score_display = score
    else:
        pid = str(item.get('product_id'))
        score = item.get('score', 0.0)
        row = meta_df[meta_df['product_id'] == pid].iloc[0]
        score_display = score

    name = row['product_name']
    price = row.get('discounted_price', '')
    rating = row.get('rating', '')
    img = row.get('img_link', '')

    st.markdown("<div class='product-card'>", unsafe_allow_html=True)
    cols = st.columns([1, 4])
    with cols[0]:
        img_obj = get_image_cached(img)
        if img_obj is not None:
            st.image(img_obj, width=120)
        else:
            st.markdown("<div style='width:120px;height:80px;background:#111;border-radius:6px;'></div>", unsafe_allow_html=True)
    with cols[1]:
        st.markdown(f"<div style='font-weight:700'>{html.escape(name)}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='small-muted'>Price: {price} &nbsp; • &nbsp; Rating: {rating}</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='margin-top:6px'><span class='badge score'>Score: {score_display:.3f}</span></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------------
# SHOW SIDE-BY-SIDE RESULTS
# -------------------------
left, right = st.columns(2)
with left:
    st.header("Content-based (embedding)")
    if len(content_recs) == 0:
        st.write("No content-based recommendations found.")
    else:
        for it in content_recs:
            render_result(it, meta)

with right:
    st.header("Hybrid (embedding + rating + price)")
    if len(hybrid_recs) == 0:
        st.write("No hybrid recommendations found.")
    else:
        for it in hybrid_recs:
            render_result(it, meta)

st.markdown("---")
st.caption("Improved UI: fuzzy search, cached images, safer image handling, nicer cards. Tweak styles as needed.")

