import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
sys.path.append('.')
from utils.data_loader import get_full_df
from utils.chart_helpers import COLORS

st.set_page_config(page_title="Profit Leakage", page_icon="🔴", layout="wide")
st.title("🔴 Profit Leakage Tracker")
st.markdown("Diagnose exactly where profit is being destroyed — by discount, category, and region.")
st.markdown("---")

df = get_full_df()

# ── Sidebar ────────────────────────────────────────────────────────────
st.sidebar.header("Filters")
sel_cat = st.sidebar.multiselect(
    "Category", df['category'].unique().tolist(),
    default=df['category'].unique().tolist()
)
sel_seg = st.sidebar.multiselect(
    "Segment", df['segment'].unique().tolist(),
    default=df['segment'].unique().tolist()
)
sel_reg = st.sidebar.multiselect(
    "Region", df['region'].unique().tolist(),
    default=df['region'].unique().tolist()
)

df_f = df[
    df['category'].isin(sel_cat) &
    df['segment'].isin(sel_seg)  &
    df['region'].isin(sel_reg)
]

# ── Discount band ──────────────────────────────────────────────────────
df_f = df_f.copy()
df_f['discount_band'] = pd.cut(
    df_f['discount'],
    bins=[-0.001, 0.0001, 0.20, 0.40, 1.0],
    labels=['No discount','Low (1–20%)','Medium (21–40%)','High (>40%)']
)

# ── KPIs ───────────────────────────────────────────────────────────────
loss_val  = abs(df_f.loc[df_f['profit'] < 0, 'profit'].sum())
loss_rate = df_f['is_loss'].mean() * 100
high_disc_loss = abs(df_f.loc[
    (df_f['discount'] > 0.4) & (df_f['profit'] < 0), 'profit'
].sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Profit Destroyed",       f"${loss_val:,.0f}")
k2.metric("Loss-Order Rate",        f"{loss_rate:.1f}%")
k3.metric("High-Discount Losses",   f"${high_disc_loss:,.0f}")
k4.metric("Recovery Potential",
          f"${high_disc_loss:,.0f}",
          delta="if >40% discounts eliminated", delta_color="off")

st.markdown("---")

# ── Row 1: discount scatter + band bar ────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    fig = px.scatter(
        df_f.sample(min(3000, len(df_f)), random_state=42),
        x='discount', y='margin_pct',
        color='category',
        opacity=0.35, size_max=6,
        title='Discount rate vs margin % by category',
        labels={'discount':'Discount rate','margin_pct':'Margin %'},
        color_discrete_map={
            'Furniture':'#E74C3C',
            'Office Supplies':'#3498DB',
            'Technology':'#2ECC71'
        },
        height=380,
    )
    fig.add_hline(y=0,    line_dash='dash', line_color='black',
                  annotation_text='Break-even')
    fig.add_vline(x=0.20, line_dash='dot',  line_color='orange',
                  annotation_text='20% threshold')
    fig.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    fig.update_xaxes(tickformat='.0%')
    fig.update_yaxes(tickformat='.0%')
    st.plotly_chart(fig, use_container_width=True)

with c2:
    band_stats = (
        df_f.groupby('discount_band', observed=True)
        .agg(profit=('profit','sum'), loss_rate=('is_loss','mean'))
        .reset_index()
    )
    band_stats['loss_rate'] *= 100
    colors = [COLORS['success'] if v >= 0 else COLORS['primary']
              for v in band_stats['profit']]
    fig2 = go.Figure(go.Bar(
        x=band_stats['discount_band'].astype(str),
        y=band_stats['profit'],
        marker_color=colors,
        text=[f'${v:,.0f}' for v in band_stats['profit']],
        textposition='outside',
    ))
    fig2.add_hline(y=0, line_dash='dash', line_color='black')
    fig2.update_layout(
        title='Total profit by discount band',
        plot_bgcolor='white', paper_bgcolor='white',
        height=380, showlegend=False
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Sub-category breakdown ─────────────────────────────────────────────
st.markdown("### Sub-category P&L")
subcat = (
    df_f.groupby('sub_category', observed=True)
    .agg(
        revenue    = ('sales',      'sum'),
        profit     = ('profit',     'sum'),
        avg_margin = ('margin_pct', 'mean'),
        avg_disc   = ('discount',   'mean'),
        loss_rate  = ('is_loss',    'mean'),
    )
    .reset_index()
    .sort_values('profit')
)
subcat['avg_margin'] *= 100
subcat['avg_disc']   *= 100
subcat['loss_rate']  *= 100

fig3 = px.bar(
    subcat, x='profit', y='sub_category',
    orientation='h',
    color='profit',
    color_continuous_scale=['#E74C3C','#F39C12','#2ECC71'],
    title='Total profit by sub-category (red = loss-making)',
    text=subcat['profit'].apply(lambda x: f'${x:,.0f}'),
    height=500,
)
fig3.add_vline(x=0, line_dash='dash', line_color='black')
fig3.update_layout(plot_bgcolor='white', paper_bgcolor='white',
                   coloraxis_showscale=False)
st.plotly_chart(fig3, use_container_width=True)

# ── Detail table ───────────────────────────────────────────────────────
st.markdown("### Detailed breakdown")
display = subcat.copy()
display['profit']     = display['profit'].apply(lambda x: f'${x:,.0f}')
display['revenue']    = display['revenue'].apply(lambda x: f'${x:,.0f}')
display['avg_margin'] = display['avg_margin'].apply(lambda x: f'{x:.1f}%')
display['avg_disc']   = display['avg_disc'].apply(lambda x: f'{x:.1f}%')
display['loss_rate']  = display['loss_rate'].apply(lambda x: f'{x:.1f}%')
st.dataframe(display, use_container_width=True, hide_index=True)