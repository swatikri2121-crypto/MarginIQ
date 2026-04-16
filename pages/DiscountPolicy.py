import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
sys.path.append('.')
from utils.data_loader import get_full_df, load_elasticity
from utils.chart_helpers import COLORS

st.set_page_config(page_title="Discount Policy", page_icon="💰", layout="wide")
st.title("💰 Discount Policy Recommendations")
st.markdown("Elasticity-based discount caps per sub-category.")
st.markdown("---")

df    = get_full_df()
elast = load_elasticity()

# ── Build policy table ─────────────────────────────────────────────────
current = (
    df.groupby('sub_category', observed=True)
    .agg(
        current_disc = ('discount',   'mean'),
        avg_margin   = ('margin_pct', 'mean'),
        loss_rate    = ('is_loss',    'mean'),
        total_profit = ('profit',     'sum'),
    )
    .reset_index()
)
current['current_disc'] *= 100
current['avg_margin']   *= 100
current['loss_rate']    *= 100

policy = current.merge(
    elast[['sub_category','elasticity','margin_erosion_pp']],
    on='sub_category', how='left'
)

def rec_max(row):
    if row['avg_margin'] < 0:        return 0.0
    if pd.isna(row['elasticity']):   return 10.0
    if abs(row['elasticity']) < 0.5: return 5.0
    if abs(row['elasticity']) < 1.0: return 15.0
    return 25.0

def action_label(row):
    gap = row['rec_max_disc'] - row['current_disc']
    if gap < -10: return 'REDUCE NOW'
    if gap < -3:  return 'Reduce soon'
    if abs(gap) <= 3: return 'OK'
    return 'Room to grow'

# ── Clean action labels — NO emoji (plotly can't use them as colors) ───
policy['rec_max_disc'] = policy.apply(rec_max, axis=1)
policy['action']       = policy.apply(action_label, axis=1)
policy['gap']          = policy['rec_max_disc'] - policy['current_disc']

# ── Color map for action — plain strings only ──────────────────────────
ACTION_COLORS = {
    'REDUCE NOW'   : '#E74C3C',
    'Reduce soon'  : '#F39C12',
    'OK'           : '#2ECC71',
    'Room to grow' : '#3498DB',
}

# ── Sidebar ────────────────────────────────────────────────────────────
st.sidebar.header("Filter")
sel_action = st.sidebar.multiselect(
    "Action status",
    policy['action'].unique().tolist(),
    default=policy['action'].unique().tolist()
)
pf = policy[policy['action'].isin(sel_action)].copy()

# ── KPIs ───────────────────────────────────────────────────────────────
urgent = (policy['action'] == 'REDUCE NOW').sum()
k1, k2, k3 = st.columns(3)
k1.metric("Need immediate reduction", f"{urgent} / {len(policy)}")
k2.metric("Avg current discount",     f"{policy['current_disc'].mean():.1f}%")
k3.metric("Avg recommended max",      f"{policy['rec_max_disc'].mean():.1f}%")

st.markdown("---")

# ── Chart 1: current vs recommended ───────────────────────────────────
fig = go.Figure()
fig.add_trace(go.Bar(
    name='Current avg discount',
    y=pf['sub_category'], x=pf['current_disc'],
    orientation='h',
    marker_color=COLORS['primary'],
    opacity=0.85,
))
fig.add_trace(go.Bar(
    name='Recommended max',
    y=pf['sub_category'], x=pf['rec_max_disc'],
    orientation='h',
    marker_color=COLORS['success'],
    opacity=0.85,
))
fig.update_layout(
    barmode='overlay',
    title='Current discount vs recommended max by sub-category',
    plot_bgcolor='white', paper_bgcolor='white',
    height=500,
    legend=dict(orientation='h', y=1.05),
    xaxis_title='Discount %',
)
st.plotly_chart(fig, use_container_width=True)

# ── Chart 2: elasticity scatter — color by action (plain strings) ──────
st.markdown("### Elasticity — is discounting justified?")
pf_clean = pf.dropna(subset=['elasticity']).copy()

if len(pf_clean) > 0:
    # Map colors manually — avoid passing emoji to plotly color param
    pf_clean['marker_color'] = pf_clean['action'].map(ACTION_COLORS).fillna('#95A5A6')

    fig2 = go.Figure()
    for action_val, group in pf_clean.groupby('action'):
        fig2.add_trace(go.Scatter(
            x=group['elasticity'],
            y=group['margin_erosion_pp'],
            mode='markers+text',
            name=action_val,
            text=group['sub_category'],
            textposition='top center',
            textfont=dict(size=9),
            marker=dict(
                size=np.where(group['total_profit'] > 0,
                              np.clip(group['total_profit'] / 500, 8, 30),
                              10).tolist(),
                color=ACTION_COLORS.get(action_val, '#95A5A6'),
                opacity=0.8,
                line=dict(width=1, color='white')
            )
        ))

    fig2.add_vline(x=1,  line_dash='dash', line_color='gray',
                   annotation_text='|E|=1')
    fig2.add_vline(x=-1, line_dash='dash', line_color='gray')
    fig2.add_hline(y=0,  line_dash='dot',  line_color='lightgray')
    fig2.update_layout(
        title='Elasticity vs margin erosion<br>'
              '<sup>Size = total profit | Red = reduce discount immediately</sup>',
        xaxis_title='Elasticity (|E|<1 = inelastic = discount not justified)',
        yaxis_title='Margin erosion (pp) when discounted',
        plot_bgcolor='white', paper_bgcolor='white',
        height=450,
        legend=dict(orientation='h', y=1.08)
    )
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("No elasticity data available for selected filters.")

# ── Policy table ───────────────────────────────────────────────────────
st.markdown("### Policy table")
tbl = pf[[
    'sub_category','current_disc','rec_max_disc',
    'avg_margin','elasticity','loss_rate','action'
]].copy()
tbl.columns = ['Sub-category','Current disc %','Rec max %',
               'Avg margin %','Elasticity','Loss rate %','Action']
for c in ['Current disc %','Rec max %','Avg margin %','Loss rate %']:
    tbl[c] = tbl[c].apply(lambda x: f'{x:.1f}%')
tbl['Elasticity'] = tbl['Elasticity'].apply(
    lambda x: f'{x:.3f}' if pd.notna(x) else '—')

# Color rows by action
def color_row(row):
    c = ACTION_COLORS.get(row['Action'], '#FFFFFF')
    return [f'background-color: {c}22'] * len(row)

st.dataframe(
    tbl.style.apply(color_row, axis=1),
    use_container_width=True,
    hide_index=True
)

csv = pf.to_csv(index=False)
st.download_button(
    "⬇️ Download policy table (CSV)",
    csv, 'discount_policy.csv', 'text/csv'
)