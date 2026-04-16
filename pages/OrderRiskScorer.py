import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys
sys.path.append('.')
from utils.data_loader import load_model, get_full_df
from utils.chart_helpers import COLORS

st.set_page_config(page_title="Order Risk Scorer", page_icon="⚡", layout="wide")
st.title("⚡ Order Risk Scorer")
st.markdown("Score a new order in real time — will it be loss-making?")
st.markdown("---")

clf = load_model('model_B_loss_classifier.pkl')
reg = load_model('model_A_profit_regressor.pkl')
df  = get_full_df()

ORDER_FEATURES = [
    'quantity','discount','price','ship_lag',
    'ship_mode_le','segment_le','region_le',
    'category_le','sub_category_le','sub_category_target_enc',
    'month_sin','month_cos','is_q4','order_month','order_year',
    'prod_avg_margin','prod_avg_discount',
    'prod_loss_rate','prod_buyer_count','prod_disc_sensitivity',
    'cust_avg_margin','cust_avg_discount',
    'cust_loss_rate','cust_total_orders','rfm_score',
]

tab1, tab2 = st.tabs(["🎯 Score a new order", "📊 Batch risk view"])

# ── TAB 1: Real-time scorer ────────────────────────────────────────────
with tab1:
    st.markdown("### Enter order details")
    c1, c2, c3 = st.columns(3)

    with c1:
        category   = st.selectbox("Category",
            ['Furniture','Office Supplies','Technology'])
        sub_cat    = st.selectbox("Sub-category",
            sorted(df['sub_category'].unique().tolist()))
        segment    = st.selectbox("Customer segment",
            ['Consumer','Corporate','Home Office'])

    with c2:
        region     = st.selectbox("Region",
            ['West','East','Central','South'])
        ship_mode  = st.selectbox("Ship mode",
            ['Standard Class','Second Class','First Class','Same Day'])
        quantity   = st.slider("Quantity", 1, 14, 2)

    with c3:
        price      = st.number_input("Unit price ($)", 1.0, 5000.0, 50.0, 5.0)
        discount   = st.slider("Discount %", 0, 80, 0, 5) / 100
        ship_lag   = st.slider("Ship lag (days)", 0, 7, 3)

    sales = price * quantity * (1 - discount)

    st.markdown(f"**Calculated order value:** ${sales:,.2f}")

    if st.button("🔍 Score this order", type="primary"):
        if clf is None:
            st.error("Model not found. Ensure model_B_loss_classifier.pkl "
                     "is in the /models directory.")
        else:
            # Encode inputs using same logic as NB3
            from sklearn.preprocessing import LabelEncoder
            cat_maps = {
                'ship_mode' : {'Standard Class':0,'Second Class':1,
                               'First Class':2,'Same Day':3},
                'segment'   : {'Consumer':0,'Corporate':1,'Home Office':2},
                'region'    : {'Central':0,'East':1,'South':2,'West':3},
                'category'  : {'Furniture':0,'Office Supplies':1,'Technology':2},
            }

            sub_target = df.groupby('sub_category', observed=True)[
                'margin_pct'].mean()
            sub_cats_sorted = sorted(df['sub_category'].unique())
            sub_le = {s: i for i, s in enumerate(sub_cats_sorted)}

            # Product context — use median of selected sub-category
            prod_ctx = df[df['sub_category'] == sub_cat].agg({
                'margin_pct' : 'mean',
                'discount'   : 'mean',
                'is_loss'    : 'mean',
                'product_id' : 'nunique',
                'profit_margin': 'mean',
            })

            month_now = pd.Timestamp.now().month
            year_now  = pd.Timestamp.now().year

            row = {
                'quantity'                : quantity,
                'discount'                : discount,
                'price'                   : price,
                'ship_lag'                : ship_lag,
                'ship_mode_le'            : cat_maps['ship_mode'].get(ship_mode, 0),
                'segment_le'              : cat_maps['segment'].get(segment, 0),
                'region_le'               : cat_maps['region'].get(region, 0),
                'category_le'             : cat_maps['category'].get(category, 0),
                'sub_category_le'         : sub_le.get(sub_cat, 0),
                'sub_category_target_enc' : sub_target.get(sub_cat, 0),
                'month_sin'               : np.sin(2*np.pi*month_now/12),
                'month_cos'               : np.cos(2*np.pi*month_now/12),
                'is_q4'                   : int(month_now in [10,11,12]),
                'order_month'             : month_now,
                'order_year'              : year_now,
                'prod_avg_margin'         : prod_ctx.get('margin_pct', 0.2),
                'prod_avg_discount'       : prod_ctx.get('discount', 0.15),
                'prod_loss_rate'          : prod_ctx.get('is_loss', 0.18),
                'prod_buyer_count'        : prod_ctx.get('product_id', 10),
                'prod_disc_sensitivity'   : prod_ctx.get('profit_margin', -0.3),
                'cust_avg_margin'         : 0.12,
                'cust_avg_discount'       : 0.15,
                'cust_loss_rate'          : 0.18,
                'cust_total_orders'       : 5,
                'rfm_score'               : 222,
            }

            X_new = pd.DataFrame([row])[ORDER_FEATURES]
            loss_prob    = clf.predict_proba(X_new)[0, 1]
            profit_score = reg.predict(X_new)[0] if reg else None

            st.markdown("---")
            r1, r2, r3 = st.columns(3)

            r1.metric("Loss risk score", f"{loss_prob:.3f}",
                      delta="HIGH" if loss_prob >= 0.35 else "LOW",
                      delta_color="inverse" if loss_prob >= 0.35 else "normal")

            if profit_score is not None:
                r2.metric("Projected profit", f"${profit_score:,.2f}",
                          delta="Loss order" if profit_score < 0 else "Profitable",
                          delta_color="inverse" if profit_score < 0 else "normal")

            r3.metric("Order value", f"${sales:,.2f}")

            if loss_prob >= 0.35:
                st.markdown("""
                <div style="background:#FDECEA;border-left:4px solid #E74C3C;
                padding:1rem;border-radius:0 8px 8px 0;margin-top:1rem">
                <strong>⚠️ HIGH RISK — Manager approval recommended</strong><br>
                This order has a {:.1%} probability of being loss-making.
                Consider reducing the discount or adjusting the price before confirming.
                </div>
                """.format(loss_prob), unsafe_allow_html=True)
            else:
                st.markdown("""
                <div style="background:#EAFAF1;border-left:4px solid #2ECC71;
                padding:1rem;border-radius:0 8px 8px 0;margin-top:1rem">
                <strong>✅ LOW RISK — Order looks profitable</strong><br>
                Loss probability is {:.1%} — below the 35% threshold.
                </div>
                """.format(loss_prob), unsafe_allow_html=True)

            # ── Gauge chart ────────────────────────────────────────────
            fig = go.Figure(go.Indicator(
                mode='gauge+number',
                value=loss_prob * 100,
                title={'text': 'Loss risk %'},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': '#E74C3C' if loss_prob >= 0.35 else '#2ECC71'},
                    'steps': [
                        {'range': [0, 35],  'color': '#EAFAF1'},
                        {'range': [35, 65], 'color': '#FEF9E7'},
                        {'range': [65, 100],'color': '#FDECEA'},
                    ],
                    'threshold': {
                        'line': {'color':'black','width':3},
                        'thickness':0.75,'value':35
                    },
                },
                number={'suffix': '%', 'font': {'size': 36}}
            ))
            fig.update_layout(height=280, paper_bgcolor='white')
            st.plotly_chart(fig, use_container_width=True)

# ── TAB 2: Batch risk view ─────────────────────────────────────────────
with tab2:
    st.markdown("### All orders — risk score distribution")

    risk_thresh = st.slider("Risk threshold", 0.10, 0.80, 0.35, 0.05)

    flagged = df[df['loss_risk_score'] >= risk_thresh]
    st.markdown(f"**{len(flagged):,}** orders flagged at threshold **{risk_thresh:.0%}**  "
                f"({len(flagged)/len(df):.1%} of all orders)")

    fig4 = px.histogram(
        df, x='loss_risk_score', nbins=50,
        color_discrete_sequence=[COLORS['info']],
        title='Loss risk score distribution across all orders',
        labels={'loss_risk_score': 'Loss risk score'},
        height=320,
    )
    fig4.add_vline(x=risk_thresh, line_dash='dash', line_color='red',
                   annotation_text=f'Threshold: {risk_thresh:.0%}')
    fig4.update_layout(plot_bgcolor='white', paper_bgcolor='white')
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown("### Flagged orders detail")
    show_cols = ['order_id','customer_id','category','sub_category',
                 'region','sales','discount','profit','loss_risk_score','is_loss']
    tbl = (
        flagged[show_cols]
        .sort_values('loss_risk_score', ascending=False)
        .head(200)
        .copy()
    )
    tbl['loss_risk_score'] = tbl['loss_risk_score'].round(3)
    tbl['sales']           = tbl['sales'].apply(lambda x: f'${x:,.2f}')
    tbl['profit']          = tbl['profit'].apply(lambda x: f'${x:,.2f}')
    tbl['discount']        = tbl['discount'].apply(lambda x: f'{x:.0%}')
    st.dataframe(tbl, use_container_width=True, hide_index=True, height=350)