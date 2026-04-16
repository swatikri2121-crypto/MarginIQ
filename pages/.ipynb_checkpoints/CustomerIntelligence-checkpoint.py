import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
sys.path.append('.')
from utils.data_loader import load_churn_scores, load_customer_features, rfm_label
from utils.chart_helpers import RFM_COLORS

st.set_page_config(page_title="Customer Intelligence", page_icon="👥", layout="wide")
st.title("👥 Customer Intelligence")
st.markdown("RFM segmentation, CLTV, churn risk — and who to call first.")
st.markdown("---")

churn   = load_churn_scores()
cust_df = load_customer_features()

cust_df['rfm_segment']   = cust_df['rfm_score'].apply(rfm_label)
cust_full = cust_df.merge(
    churn[['customer_id','churn_risk_score','recommended_action']],
    on='customer_id', how='left'
)

# ── Sidebar ────────────────────────────────────────────────────────────
st.sidebar.header("Filters")
sel_seg  = st.sidebar.multiselect("Segment",
    cust_full['segment'].unique().tolist(),
    default=cust_full['segment'].unique().tolist())
sel_rfm  = st.sidebar.multiselect("RFM Segment",
    cust_full['rfm_segment'].unique().tolist(),
    default=cust_full['rfm_segment'].unique().tolist())
min_cltv = st.sidebar.slider("Min CLTV ($)", 0, 3000, 0, 50)

cf = cust_full[
    cust_full['segment'].isin(sel_seg) &
    cust_full['rfm_segment'].isin(sel_rfm) &
    (cust_full['cltv_pred'] >= min_cltv)
]

# ── KPIs ───────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers shown",   f"{len(cf):,}")
k2.metric("Avg CLTV",         f"${cf['cltv_pred'].mean():,.0f}")
k3.metric("High churn risk",  f"{(cf['churn_risk_score']>=0.75).sum()}")
k4.metric("Avg recency",      f"{cf['recency_days'].mean():.0f} days")

st.markdown("---")

# ── Scatter + segment bar ──────────────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    fig = px.scatter(
        cf, x='recency_days', y='cltv_pred',
        color='rfm_segment',
        size='monetary',
        size_max=25,
        hover_data=['customer_name','segment','frequency','monetary'],
        color_discrete_map=RFM_COLORS,
        title='RFM scatter: recency vs CLTV\n(size = monetary value)',
        labels={'recency_days':'Recency (days)','cltv_pred':'Predicted CLTV ($)'},
        height=420,
    )
    fig.add_vline(x=180, line_dash='dash', line_color='red',
                  annotation_text='180-day threshold')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    st.plotly_chart(fig, use_container_width=True)

with c2:
    seg_counts = cf['rfm_segment'].value_counts().reset_index()
    seg_counts.columns = ['rfm_segment','count']
    seg_cltv = cf.groupby('rfm_segment')['cltv_pred'].mean().reset_index()
    seg_counts = seg_counts.merge(seg_cltv, on='rfm_segment')

    fig2 = px.bar(
        seg_counts, x='rfm_segment', y='count',
        color='rfm_segment',
        color_discrete_map=RFM_COLORS,
        title='Customer count by RFM segment',
        text='count',
        height=420,
    )
    fig2.update_layout(plot_bgcolor='white', paper_bgcolor='white',
                       showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

# ── Churn risk distribution ────────────────────────────────────────────
st.markdown("### Churn risk distribution")
c3, c4 = st.columns(2)

with c3:
    fig3 = px.histogram(
        cf, x='churn_risk_score', nbins=40,
        color_discrete_sequence=[RFM_COLORS['At Risk']],
        title='Churn risk score distribution',
        labels={'churn_risk_score':'Churn risk score'},
        height=320,
    )
    fig3.add_vline(x=0.50, line_dash='dash', line_color='black',
                   annotation_text='0.50')
    fig3.add_vline(x=0.75, line_dash='dot', line_color='red',
                   annotation_text='0.75 high-risk')
    fig3.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.markdown("**Priority action list**")
    action_tbl = (
        cf.sort_values('churn_risk_score', ascending=False)
        [[
            'customer_name','rfm_segment','churn_risk_score',
            'cltv_pred','recency_days','recommended_action'
        ]]
        .head(20)
        .rename(columns={
            'customer_name'    : 'Customer',
            'rfm_segment'      : 'Segment',
            'churn_risk_score' : 'Churn Risk',
            'cltv_pred'        : 'CLTV ($)',
            'recency_days'     : 'Recency',
            'recommended_action': 'Action',
        })
    )
    action_tbl['Churn Risk'] = action_tbl['Churn Risk'].round(3)
    action_tbl['CLTV ($)']   = action_tbl['CLTV ($)'].apply(lambda x: f'${x:,.0f}')
    st.dataframe(action_tbl, use_container_width=True,
                 hide_index=True, height=300)

# ── Download button ────────────────────────────────────────────────────
csv = cf.sort_values('churn_risk_score', ascending=False).to_csv(index=False)
st.download_button(
    "⬇️ Download full customer action list (CSV)",
    data=csv,
    file_name='customer_action_list.csv',
    mime='text/csv',
)