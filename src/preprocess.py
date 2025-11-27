# preprocess.py
"""
Reads ./data/amazon.csv -> cleans fields -> writes ./data/amazon_clean.csv
Produces:
 - product_id (string)
 - product_name (string)
 - category (string)
 - discounted_price (int)
 - actual_price (int or NaN)
 - discount_percentage (float or NaN)
 - rating (float or NaN)
 - rating_count (int)
 - about_product (string)
 - user_reviews (string)
 - img_link, product_link
 - combined_text (string)  # for embedding
"""

import pandas as pd
import numpy as np
import re
import os
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
INPUT = DATA_DIR / "raw/amazon.csv"
OUTPUT = DATA_DIR / "amazon_clean.csv"

def clean_price(x):
    if pd.isna(x): return np.nan
    s = str(x)
    # remove currency symbols and whitespace
    s = s.replace('₹', '').replace('Rs.', '').replace('INR', '')
    # remove non digit/., characters (commas)
    s = re.sub(r'[^\d\.]', '', s)
    if s == '':
        return np.nan
    try:
        if '.' in s:
            return int(float(s))
        else:
            return int(s)
    except:
        return np.nan

def clean_percentage(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    s = s.replace('%','')
    s = s.replace('off','').strip()
    s = re.sub(r'[^\d\.]', '', s)
    try:
        return float(s)
    except:
        return np.nan

def clean_rating(x):
    try:
        if pd.isna(x): return np.nan
        s = str(x).strip()
        s = s.replace('/5','')
        s = re.sub(r'[^0-9\.]', '', s)
        return float(s)
    except:
        return np.nan

def clean_count(x):
    try:
        if pd.isna(x): return 0
        s = str(x).strip()
        s = s.replace(',', '')
        digits = re.sub(r'[^\d]', '', s)
        return int(digits) if digits != '' else 0
    except:
        return 0

def join_text(*parts):
    parts_clean = []
    for p in parts:
        if pd.isna(p): continue
        s = str(p).strip()
        if len(s) > 0:
            parts_clean.append(s)
    return " ".join(parts_clean)

def flatten_category(x):
    # convert pipe-separated to " > " or keep original if different
    if pd.isna(x):
        return ""
    s = str(x)
    s = s.replace("|", " > ")
    s = s.replace("/", " > ")
    return s

def main():
    print("Loading", INPUT)
    df = pd.read_csv(INPUT)
    print("Original shape:", df.shape)

    # Ensure product_id exists
    if 'product_id' not in df.columns and 'asin' in df.columns:
        df.rename(columns={'asin':'product_id'}, inplace=True)

    # Standardize column names to lower-case
    df.columns = [c.strip() for c in df.columns]

    # Required columns fallback if missing
    for col in ['product_name','category','discounted_price','actual_price','discount_percentage','rating','rating_count','about_product','user_reviews','img_link','product_link']:
        if col not in df.columns:
            df[col] = np.nan

    out = pd.DataFrame()
    out['product_id'] = df['product_id'].astype(str)
    out['product_name'] = df['product_name'].astype(str)
    out['category'] = df['category'].apply(flatten_category)
    out['discounted_price'] = df['discounted_price'].apply(clean_price)
    out['actual_price'] = df['actual_price'].apply(clean_price) if 'actual_price' in df.columns else np.nan
    out['discount_percentage'] = df['discount_percentage'].apply(clean_percentage)
    out['rating'] = df['rating'].apply(clean_rating)
    out['rating_count'] = df['rating_count'].apply(clean_count)
    out['about_product'] = df['about_product'].fillna('').astype(str)
    out['user_reviews'] = df['user_reviews'].fillna('').astype(str)
    out['img_link'] = df['img_link'].fillna('').astype(str)
    out['product_link'] = df['product_link'].fillna('').astype(str)

    # combined text for embeddings (tune fields as you like)
    out['combined_text'] = out['product_name'] + ". " + out['category'] + ". " + out['about_product'] + ". " + out['user_reviews']

    # optionally drop duplicates by product_id or by name
    out = out.drop_duplicates(subset=['product_id'])
    print("Cleaned shape:", out.shape)

    out.to_csv(OUTPUT, index=False)
    print("Wrote cleaned CSV to", OUTPUT)

if __name__ == "__main__":
    main()
