import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import sys
sys.path.append('.')
from utils.data_loader import get_full_df, load_customer_features, rfm_label
from utils.chart_helpers import COLORS, REGION_COLORS

st.set_page_config(page_title="Executive Summary", page_icon="📋", layout="wide")
st.title("📋 Executive Summary")
st.markdown("High-level business performance — designed for VP / C-Suite.")
st.markdown("---")

df      = get_full_df()
cust_df = load_customer_features()

# ── Sidebar filters ────────────────────────────────────────────────────
st.sidebar.header("Filters")
years    = sorted(df['order_year'].dropna().astype(int).unique())
sel_year = st.sidebar.multiselect("Year", years, default=years)
regions  = sorted(df['region'].dropna().unique())
sel_reg  = st.sidebar.multiselect("Region", regions, default=regions)

df_f = df[
    df['order_year'].astype(int).isin(sel_year) &
    df['region'].isin(sel_reg)
].copy()

# ── KPI row ────────────────────────────────────────────────────────────
total_rev    = df_f['sales'].sum()
total_profit = df_f['profit'].sum()
margin_pct   = total_profit / total_rev * 100 if total_rev > 0 else 0
loss_rate    = df_f['is_loss'].mean() * 100
loss_value   = abs(df_f.loc[df_f['profit'] < 0, 'profit'].sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Revenue",    f"${total_rev:,.0f}")
k2.metric("Net Profit",       f"${total_profit:,.0f}")
k3.metric("Margin %",         f"{margin_pct:.1f}%")
k4.metric("Loss-Order Rate",  f"{loss_rate:.1f}%",
          delta=f"-{loss_rate:.1f}% target: 0%", delta_color="inverse")
k5.metric("Profit Destroyed", f"${loss_value:,.0f}",
          delta="recoverable", delta_color="inverse")

st.markdown("---")

# ── Build period column safely ─────────────────────────────────────────
df_f['order_year']  = df_f['order_year'].astype(int)
df_f['order_month'] = df_f['order_month'].astype(int)
df_f['period'] = pd.to_datetime(
    df_f['order_year'].astype(str) + '-' +
    df_f['order_month'].astype(str).str.zfill(2) + '-01'
)

monthly = (
    df_f.groupby('period')
    .agg(revenue=('sales','sum'), profit=('profit','sum'))
    .reset_index()
    .sort_values('period')
)

# ── Row 1: Revenue trend + Category split ─────────────────────────────
c1, c2 = st.columns(2)

with c1:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly['period'], y=monthly['revenue'],
        name='Revenue', line=dict(color=COLORS['info'], width=2),
        fill='tozeroy', fillcolor='rgba(52,152,219,0.1)'
    ))
    fig.add_trace(go.Scatter(
        x=monthly['period'], y=monthly['profit'],
        name='Profit', line=dict(color=COLORS['success'], width=2),
    ))
    fig.add_hline(y=0, line_dash='dash', line_color='red', line_width=1)
    fig.update_layout(
        title='Monthly revenue & profit',
        plot_bgcolor='white', paper_bgcolor='white',
        height=350, legend=dict(orientation='h', y=1.1)
    )
    st.plotly_chart(fig, use_container_width=True)

with c2:
    cat_pnl = (
        df_f.groupby('category', observed=True)
        .agg(revenue=('sales','sum'), profit=('profit','sum'))
        .reset_index()
    )
    fig2 = px.bar(
        cat_pnl, x='category', y=['revenue','profit'],
        barmode='group', title='Revenue vs profit by category',
        color_discrete_map={
            'revenue': COLORS['info'],
            'profit' : COLORS['success']
        },
        height=350
    )
    fig2.add_hline(y=0, line_dash='dash', line_color='red')
    fig2.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        legend=dict(orientation='h', y=1.1)
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Row 2: Region bar + YoY table ─────────────────────────────────────
c3, c4 = st.columns(2)

with c3:
    reg_pnl = (
        df_f.groupby('region', observed=True)
        .agg(revenue=('sales','sum'), profit=('profit','sum'),
             margin=('margin_pct','mean'), loss_rate=('is_loss','mean'))
        .reset_index()
    )
    reg_pnl['margin']    *= 100
    reg_pnl['loss_rate'] *= 100
    fig3 = px.bar(
        reg_pnl.sort_values('profit'),
        x='profit', y='region', orientation='h',
        color='profit',
        color_continuous_scale=['#E74C3C','#F39C12','#2ECC71'],
        title='Total profit by region',
        height=320,
        text=reg_pnl.sort_values('profit')['profit'].apply(
            lambda x: f'${x:,.0f}')
    )
    fig3.add_vline(x=0, line_dash='dash', line_color='black')
    fig3.update_layout(
        plot_bgcolor='white', paper_bgcolor='white',
        coloraxis_showscale=False
    )
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    st.markdown("**Year-over-Year Summary**")
    yoy = (
        df.groupby('order_year')
        .agg(revenue=('sales','sum'), profit=('profit','sum'),
             orders=('order_id','nunique'))
        .reset_index()
        .sort_values('order_year')
    )
    yoy['margin_%']       = yoy['profit'] / yoy['revenue'] * 100
    yoy['revenue_growth'] = yoy['revenue'].pct_change() * 100
    yoy = yoy.rename(columns={
        'order_year':'Year','revenue':'Revenue',
        'profit':'Profit','orders':'Orders'
    })
    yoy['Revenue']        = yoy['Revenue'].apply(lambda x: f'${x:,.0f}')
    yoy['Profit']         = yoy['Profit'].apply(lambda x: f'${x:,.0f}')
    yoy['margin_%']       = yoy['margin_%'].apply(lambda x: f'{x:.1f}%')
    yoy['revenue_growth'] = yoy['revenue_growth'].apply(
        lambda x: f'{x:+.1f}%' if pd.notna(x) else '—')
    st.dataframe(yoy, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("**Top 5 Sub-categories by Profit**")
    top5 = (
        df_f.groupby('sub_category', observed=True)['profit']
        .sum().sort_values(ascending=False).head(5).reset_index()
    )
    top5.columns = ['Sub-category','Total Profit']
    top5['Total Profit'] = top5['Total Profit'].apply(lambda x: f'${x:,.0f}')
    st.dataframe(top5, use_container_width=True, hide_index=True)