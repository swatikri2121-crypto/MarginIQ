import streamlit as st

st.set_page_config(
    page_title  = "MarginIQ — Retail Analytics",
    page_icon   = "📊",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #2C3E50;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #7F8C8D;
        margin-bottom: 2rem;
    }
    .insight-box {
        background: #FFF3CD;
        border-left: 4px solid #F39C12;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.75rem 0;
    }
    .danger-box {
        background: #FDECEA;
        border-left: 4px solid #E74C3C;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.75rem 0;
    }
    .success-box {
        background: #EAFAF1;
        border-left: 4px solid #2ECC71;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.75rem 0;
    }
    [data-testid="metric-container"] {
        background: #F8F9FA;
        border: 1px solid #E9ECEF;
        border-radius: 10px;
        padding: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Home page ──────────────────────────────────────────────────────────
st.markdown('<div class="main-header">📊 MarginIQ</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Retail Performance & Customer Intelligence Dashboard</div>',
            unsafe_allow_html=True)

st.markdown("---")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("### 🔍 What this app does")
    st.markdown("""
    - Diagnoses **profit leakage** by discount, category & region  
    - Scores every order for **loss risk** in real time  
    - Segments customers by **RFM + CLTV** for CRM action  
    - Delivers **discount policy** recommendations per sub-category  
    - Tracks **revenue forecasts** vs actuals by region  
    """)

with col2:
    st.markdown("### 📁 Navigate the pages")
    st.markdown("""
    | Page | Audience |
    |---|---|
    | Executive Summary | C-Suite / VP |
    | Profit Leakage | Finance / Category Mgrs |
    | Customer Intelligence | CRM / Marketing |
    | Discount Policy | Sales / Category Mgrs |
    | Revenue Forecast | Finance / Supply Chain |
    | Order Risk Scorer | Sales Ops / Engineering |
    """)

with col3:
    st.markdown("### ⚡ Quick facts")
    st.markdown("""
    - **9,994** order-line records (2014–2017)  
    - **793** unique customers  
    - **1,862** products across 17 sub-categories  
    - **18.7%** of orders are loss-making  
    - **4 ML models** deployed  
    """)

st.markdown("---")
st.markdown(
    "**Navigate using the sidebar →**  |  Built with Python · Streamlit · Scikit-learn · Plotly",
    unsafe_allow_html=False
)