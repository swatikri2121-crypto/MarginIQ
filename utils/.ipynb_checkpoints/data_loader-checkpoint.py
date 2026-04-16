import pandas as pd
import numpy as np
import pickle
import streamlit as st
import os

# ── Cached loaders — only read from disk once per session ──────────────

@st.cache_data
def load_base_data():
    df = pd.read_parquet('data/clean/orders_clean.parquet')
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['ship_date']  = pd.to_datetime(df['ship_date'])
    return df

@st.cache_data
def load_order_scores():
    return pd.read_parquet('data/predictions/order_scores.parquet')

@st.cache_data
def load_churn_scores():
    return pd.read_parquet('data/predictions/customer_churn_scores.parquet')

@st.cache_data
def load_forecast():
    return pd.read_parquet('data/predictions/revenue_forecast_2017.parquet')

@st.cache_data
def load_elasticity():
    return pd.read_csv('data/features/elasticity_table.csv')

@st.cache_data
def load_customer_features():
    return pd.read_parquet('data/features/customer_features.parquet')

@st.cache_resource
def load_model(model_name):
    path = f'models/{model_name}'
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        return pickle.load(f)

def get_full_df():
    """Base df merged with order scores."""
    df     = load_base_data()
    scores = load_order_scores()
    df = df.merge(
        scores[['row_id','profit_score','loss_risk_score','loss_flag_35']],
        on='row_id', how='left'
    )
    return df

def rfm_label(score):
    try:
        r = int(score) // 100
        f = (int(score) % 100) // 10
        if r == 4 and f >= 3: return 'Champion'
        if r >= 3 and f >= 2: return 'Loyal'
        if r == 4 and f == 1: return 'Recent'
        if r <= 2 and f >= 3: return 'At Risk'
        if r == 1 and f == 1: return 'Lost'
        return 'Potential'
    except:
        return 'Unknown'