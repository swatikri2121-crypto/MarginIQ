import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
sys.path.append('.')
from utils.data_loader import load_forecast
from utils.chart_helpers import REGION_COLORS, COLORS

st.set_page_config(page_title="Revenue Forecast", page_icon="📈", layout="wide")
st.title("📈 Revenue Forecast")
st.markdown("Actual vs forecast by region and category — with trust levels for Finance.")
st.markdown("---")

# ── Path constants ─────────────────────────────────────────────────────
PRED_DIR = 'data/predictions/'
pi_path  = f'{PRED_DIR}revenue_forecast_with_pi.parquet'

# ── Load forecast data ─────────────────────────────────────────────────
fc = load_forecast()
fc['period'] = pd.to_datetime(fc['period'])
fc['abs_pct_error'] = (
    np.abs(fc['revenue'] - fc['predicted']) /
    fc['revenue'].clip(lower=1) * 100
)

def mape(y_true, y_pred):
    m = y_true > 0
    return np.mean(np.abs((y_true[m] - y_pred[m]) / y_true[m])) * 100

# ── Sidebar filters ────────────────────────────────────────────────────
st.sidebar.header("Filters")
sel_reg = st.sidebar.multiselect(
    "Region",
    fc['region'].unique().tolist(),
    default=fc['region'].unique().tolist()
)
sel_cat = st.sidebar.multiselect(
    "Category",
    fc['category'].unique().tolist(),
    default=fc['category'].unique().tolist()
)

# ── fcf = filtered forecast dataframe ─────────────────────────────────
fcf = fc[
    fc['region'].isin(sel_reg) &
    fc['category'].isin(sel_cat)
].copy()

# ── KPIs ───────────────────────────────────────────────────────────────
if len(fcf) == 0:
    st.warning("No data for selected filters. Please adjust the sidebar.")
    st.stop()

overall_mape = mape(fcf['revenue'].values, fcf['predicted'].values)
overall_rmse = np.sqrt(((fcf['revenue'] - fcf['predicted'])**2).mean())
bias         = (fcf['predicted'] - fcf['revenue']).mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Overall MAPE",     f"{overall_mape:.1f}%")
k2.metric("RMSE",             f"${overall_rmse:,.0f}")
k3.metric("Avg bias",         f"${bias:,.0f}",
          delta="positive = over-forecast", delta_color="off")
k4.metric("Months evaluated", f"{len(fcf):,}")

st.markdown("---")

# ── Load PI data if available ──────────────────────────────────────────
try:
    fc_pi    = pd.read_parquet(pi_path)
    has_pi   = True
    st.success("Prediction intervals available — showing 80% confidence bands")
except Exception:
    fc_pi  = None
    has_pi = False
    st.info("Point forecast only — run the PI cell in NB4 to enable confidence bands.")

# ── Region panels ──────────────────────────────────────────────────────
st.markdown("### Actual vs forecast by region")
regions = fcf['region'].unique()
cols    = st.columns(min(len(regions), 2))

for i, region in enumerate(regions):
    sub = (
        fcf[fcf['region'] == region]
        .groupby('period')[['revenue','predicted']]
        .sum()
        .reset_index()
        .sort_values('period')
    )

    if len(sub) == 0:
        continue

    r_mape = mape(sub['revenue'].values, sub['predicted'].values)

    with cols[i % 2]:
        fig = go.Figure()

        # ── PI band if available ───────────────────────────────────────
        if has_pi and fc_pi is not None:
            pi_region = fc_pi[fc_pi['region'] == region].copy()
            if len(pi_region) > 0 and 'order_month' in pi_region.columns:
                pi_agg = (
                    pi_region.groupby('order_month')[['lower','upper']]
                    .mean()
                    .reset_index()
                    .sort_values('order_month')
                )
                if len(pi_agg) == len(sub):
                    fig.add_trace(go.Scatter(
                        x=pd.concat([sub['period'],
                                     sub['period'].iloc[::-1]]),
                        y=pd.concat([
                            pd.Series(pi_agg['upper'].values),
                            pd.Series(pi_agg['lower'].values[::-1])
                        ]),
                        fill='toself',
                        fillcolor='rgba(52,152,219,0.12)',
                        line=dict(color='rgba(255,255,255,0)'),
                        showlegend=True,
                        name='80% PI band'
                    ))

        fig.add_trace(go.Scatter(
            x=sub['period'], y=sub['revenue'],
            name='Actual', mode='lines+markers',
            line=dict(color=REGION_COLORS.get(region, '#3498DB'), width=2),
            marker=dict(size=5)
        ))
        fig.add_trace(go.Scatter(
            x=sub['period'], y=sub['predicted'],
            name='Forecast', mode='lines+markers',
            line=dict(color='black', width=1.5, dash='dash'),
            marker=dict(size=4, symbol='square')
        ))

        trust = ('High ✅' if r_mape < 15
                 else 'Medium ⚠️' if r_mape < 25
                 else 'Low ❌')

        fig.update_layout(
            title=f'{region} — MAPE: {r_mape:.1f}% | Trust: {trust}',
            plot_bgcolor='white',
            paper_bgcolor='white',
            height=320,
            legend=dict(orientation='h', y=1.1)
        )
        st.plotly_chart(fig, use_container_width=True)

# ── Accuracy report table ──────────────────────────────────────────────
st.markdown("### Forecast accuracy report")

acc_rows = []
for region in fc['region'].unique():
    g = fc[fc['region'] == region]
    m_val = mape(g['revenue'].values, g['predicted'].values)
    acc_rows.append({
        'region'      : region,
        'MAPE_%'      : round(m_val, 2),
        'RMSE_$'      : round(np.sqrt(((g['revenue']-g['predicted'])**2).mean()), 0),
        'Bias_$'      : round((g['predicted']-g['revenue']).mean(), 0),
        'Trust level' : ('High ✅' if m_val < 15
                         else 'Medium ⚠️' if m_val < 25
                         else 'Low ❌'),
    })

acc = pd.DataFrame(acc_rows).sort_values('MAPE_%')
st.dataframe(acc, use_container_width=True, hide_index=True)
st.info(
    "**Finance guidance:** High trust → use point forecast.  "
    "Medium → add ±15% confidence band.  "
    "Low → present as a range only, not a point estimate."
)

# ── PI coverage stats ──────────────────────────────────────────────────
if has_pi and fc_pi is not None and 'in_band' in fc_pi.columns:
    st.markdown("### 80% Prediction interval coverage")

    cov_rows = []
    for region in fc_pi['region'].unique():
        g        = fc_pi[fc_pi['region'] == region]
        coverage = g['in_band'].mean() * 100
        width    = (g['upper'] - g['lower']).mean() if 'upper' in g.columns else 0
        cov_rows.append({
            'region'      : region,
            'coverage_%'  : round(coverage, 1),
            'width_$'     : f'${width:,.0f}',
            'status'      : ('✅ Good'   if 70 <= coverage <= 90
                             else '⚠️ Wide'   if coverage > 90
                             else '❌ Narrow'),
        })

    cov_df = pd.DataFrame(cov_rows)
    st.dataframe(cov_df, use_container_width=True, hide_index=True)
    st.caption(
        "Target: 70–90% coverage. "
        "Below 70% = band too narrow (overconfident). "
        "Above 90% = band too wide (uninformative)."
    )

# ── Download ───────────────────────────────────────────────────────────
csv = fcf.to_csv(index=False)
st.download_button(
    "⬇️ Download forecast data (CSV)",
    csv, 'revenue_forecast.csv', 'text/csv'
)