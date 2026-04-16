import plotly.express as px
import plotly.graph_objects as go

COLORS = {
    'primary'  : '#E74C3C',
    'success'  : '#2ECC71',
    'info'     : '#3498DB',
    'warning'  : '#F39C12',
    'purple'   : '#9B59B6',
    'dark'     : '#2C3E50',
    'muted'    : '#95A5A6',
}

SEGMENT_COLORS = {
    'Consumer'  : '#3498DB',
    'Corporate' : '#E74C3C',
    'Home Office': '#2ECC71',
}

REGION_COLORS = {
    'West'   : '#3498DB',
    'East'   : '#2ECC71',
    'Central': '#F39C12',
    'South'  : '#E74C3C',
}

RFM_COLORS = {
    'Champion' : '#1A5276',
    'Loyal'    : '#2E86C1',
    'Recent'   : '#85C1E9',
    'Potential': '#F39C12',
    'At Risk'  : '#E67E22',
    'Lost'     : '#E74C3C',
    'Unknown'  : '#95A5A6',
}

def kpi_cards(col_list, metrics: list[dict]):
    """
    metrics = [{'label': 'Revenue', 'value': '$2.3M', 'delta': '+12%'}]
    """
    for col, m in zip(col_list, metrics):
        with col:
            delta = m.get('delta', None)
            st_delta_color = m.get('delta_color', 'normal')
            col.metric(
                label=m['label'],
                value=m['value'],
                delta=delta,
                delta_color=st_delta_color,
            )

def profit_bar(df_grouped, x_col, y_col, title, color_col=None):
    colors = [COLORS['success'] if v >= 0 else COLORS['primary']
              for v in df_grouped[y_col]]
    fig = go.Figure(go.Bar(
        x=df_grouped[x_col],
        y=df_grouped[y_col],
        marker_color=colors,
        text=[f'${v:,.0f}' for v in df_grouped[y_col]],
        textposition='outside',
    ))
    fig.update_layout(
        title=title,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font_color=COLORS['dark'],
        showlegend=False,
        height=380,
    )
    fig.add_hline(y=0, line_dash='dash', line_color='black', line_width=1)
    return fig

def margin_heatmap(pivot_df, title):
    fig = px.imshow(
        pivot_df,
        color_continuous_scale='RdYlGn',
        color_continuous_midpoint=0,
        text_auto='.1f',
        title=title,
        aspect='auto',
    )
    fig.update_layout(height=350, paper_bgcolor='white')
    return fig