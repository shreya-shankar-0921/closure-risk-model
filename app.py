import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap
import numpy as np

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(page_title="Child Care Risk Dashboard", layout="wide")

st.markdown("""
    <style>
    /* 1. Import Montserrat from Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700&display=swap');

    /* 2. Change the global font to Montserrat */
    html, body, [class*="css"]  {
        font-family: 'Montserrat', sans-serif !important;
        color: #2C3E50; 
    }

    /* 3. Style the KPI Metric Cards */
    div[data-testid="metric-container"] {
        background-color: #F8F9FA;
        border: 1px solid #E9ECEF;
        padding: 5% 5% 5% 10%;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    
    /* 4. Customize specific headers */
    h1, h2, h3, h4 {
        color: #1A5276 !important; 
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 600 !important; /* Makes the headers slightly bolder */
    }
    </style>
""", unsafe_allow_html=True)

# --- 2. LOAD DATA & MODEL ---
@st.cache_data
def load_data():
    providers = pd.read_csv('active_providers.csv')
    ratings = pd.read_csv('rating_history.csv')
    ratings['Reference_Month_Year'] = pd.to_datetime(ratings['Reference_Month_Year'])
    return providers, ratings

@st.cache_resource
def load_model():
    model = joblib.load('churn_model.pkl')
    model_cols = joblib.load('model_columns.pkl')
    return model, model_cols

df, ratings_df = load_data()
model, model_cols = load_model()

@st.cache_data
def get_all_predictions(df, _model, model_cols):
    df_encoded = pd.get_dummies(df, columns=['Facility_Type', 'County', 'Region'])
    for col in model_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    X_all = df_encoded[model_cols]
    probs = _model.predict_proba(X_all)[:, 1] * 100
    df_out = df.copy()
    df_out['Risk_Score'] = probs
    return df_out

df_scored = get_all_predictions(df, model, model_cols)

@st.cache_data
def get_global_shap_importance(df, _model, model_cols):
    # Encode the data
    df_encoded = pd.get_dummies(df, columns=['Facility_Type', 'County', 'Region'])
    for col in model_cols:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    X_all = df_encoded[model_cols]
    
    # Calculate SHAP values for the whole dataset
    explainer = shap.TreeExplainer(_model)
    shap_vals = explainer(X_all).values
    
    # Get the mean absolute SHAP value for each feature (just like the notebook plot)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    
    return pd.DataFrame({
        'Feature_Raw': model_cols,
        'Importance': mean_abs_shap
    })

# --- Helper: Translate Machine Learning to Human English ---
def translate_factor(name):
    if name == 'Tenure_Months': return "Time in Business (Historical survival rates favor older facilities)"
    if name == 'Capacity': return "Licensed Capacity Size (Smaller facilities show higher historical turnover)"
    if name.startswith('County_'): return f"Local Market Trend: {name.replace('County_', '')} County"
    if name.startswith('Region_'): return f"Regional Trend: {name.replace('Region_', '')}"
    if name.startswith('Facility_Type_'): return f"Program Structure: {name.replace('Facility_Type_', '')}"
    return name

# --- 3. DASHBOARD HEADER & CONTEXT ---
st.title("Child Care Provider Risk Dashboard")
st.markdown("Identify closure risks across the state, or look into specific facilities.")
st.caption("Note: All facilities listed in this dashboard are classified as currently active based on the July 2026 data pull.")

with st.expander("How to Use This Dashboard & Methodology"):
    st.markdown("""
    **What does this dashboard do?**
    This tool is designed to help identify child care facilities that may be at risk of closing within the next year.
    
    **How do we predict risk?**
    The model uses historical patterns and is trained a machine learning algorithm (XGBoost) on 10 years of data (AllOpenFacilities files). The model analyzed thousands of facilities that closed and identified common patterns (such as facility size, age, and location). When looking at a current facility, the model compares its profile to those historical patterns to calculate a "Risk Score."
    
    **Model Performance:**
    The current model operates at approximately **84% accuracy** when tested against historical data. 
    
    **Navigation Guide:**
    * **Statewide Insights Tab:** View aggregate trends and identify which regions or program types are experiencing the most instability.
    * **Provider Deep-Dive Tab:** Search for a specific facility by ID, view their historical quality ratings, and see exactly which factors are influencing their specific risk score.
    """)
st.markdown("---")

# --- 4. CREATE TABS ---
tab1, tab2 = st.tabs(["Statewide Insights", "Provider Deep-Dive"])

# ==========================================
# TAB 1: THE LANDING PAGE
# ==========================================
with tab1:
    st.markdown("### Current Landscape Overview")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Active Providers", f"{len(df_scored):,}")
    col2.metric("Average State Risk", f"{df_scored['Risk_Score'].mean():.1f}%")
    high_risk_count = len(df_scored[df_scored['Risk_Score'] > 70])
    col3.metric("High Risk Providers (>70%)", f"{high_risk_count:,}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    c1, c2 = st.columns(2)
    with c1:
        risk_by_type = df_scored.groupby('Facility_Type')['Risk_Score'].mean().reset_index()
        fig1 = px.bar(risk_by_type, x='Facility_Type', y='Risk_Score', 
                      title="Average Risk by Program Type", 
                      color_discrete_sequence=['#A1C181'])
        fig1.update_layout(plot_bgcolor="rgba(0,0,0,0)", yaxis_title="Avg Risk Score (%)", xaxis_title="")
        st.plotly_chart(fig1, use_container_width=True)
        
    with c2:
        risk_by_county = df_scored.groupby('County')['Risk_Score'].mean().reset_index()
        risk_by_county = risk_by_county.sort_values('Risk_Score', ascending=False).head(10)
        fig2 = px.bar(risk_by_county, x='Risk_Score', y='County', orientation='h',
                      title="Top 10 Highest Risk Counties", 
                      color='Risk_Score', color_continuous_scale='Reds')
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", yaxis={'categoryorder':'total ascending'}, xaxis_title="Avg Risk Score (%)", yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.markdown("### Global Model Weighting (Top Risk Factors)")
    st.caption("These are the most heavily weighted variables the algorithm uses to evaluate risk across all facilities statewide, calculated via mean SHAP impact.")
    
    # Use our new SHAP-based global importance function
    importance_df = get_global_shap_importance(df, model, model_cols)
    
    # Filter out zero-importance features and grab the top 8
    importance_df = importance_df[importance_df['Importance'] > 0]
    importance_df = importance_df.sort_values('Importance', ascending=False).head(8)
    
    importance_df['Feature'] = importance_df['Feature_Raw'].apply(translate_factor)
    importance_df = importance_df.sort_values('Importance', ascending=True) 
    
    fig3 = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                  color_discrete_sequence=['#FE7F2D'])
    fig3.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", 
        xaxis_title="Average Impact on Risk Score Predictions", 
        yaxis_title="",
        xaxis=dict(showgrid=True, gridcolor='lightgray', showticklabels=False),
        margin=dict(l=20, r=20, t=30, b=20)
    )
    st.plotly_chart(fig3, use_container_width=True)

# ==========================================
# TAB 2: THE DEEP DIVE
# ==========================================
with tab2:
    st.sidebar.header("Filter Providers")
    st.sidebar.caption("Use the dropdowns to filter, or click and type to search directly.")
    
    facility_types = ["All"] + list(df['Facility_Type'].unique())
    selected_type = st.sidebar.selectbox("Filter by Program Type:", facility_types)
    
    counties = ["All"] + list(df['County'].unique())
    selected_county = st.sidebar.selectbox("Filter by County:", counties)
    
    filtered_df = df_scored.copy()
    if selected_type != "All":
        filtered_df = filtered_df[filtered_df['Facility_Type'] == selected_type]
    if selected_county != "All":
        filtered_df = filtered_df[filtered_df['County'] == selected_county]
        
    if filtered_df.empty:
        st.warning("No providers match these filters. Please adjust your selections.")
    else:
        selected_provider = st.sidebar.selectbox(
            "Search or Select a Provider ID:", 
            filtered_df['ProviderNumber'].unique(),
            help="You can click this box and type the ID to search directly."
        )
        provider_data = filtered_df[filtered_df['ProviderNumber'] == selected_provider]
        provider_ratings = ratings_df[ratings_df['ProviderNumber'] == selected_provider].sort_values('Reference_Month_Year')
        
        st.markdown(f"### Facility Profile: **{selected_provider}**")
        
        # Sleek KPI Cards
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Months Active", f"{int(provider_data['Tenure_Months'].values[0])}")
        m2.metric("County", provider_data['County'].values[0])
        m3.metric("Licensed Capacity", f"{int(provider_data['Capacity'].values[0])}")
        
        if not provider_ratings.empty:
            latest_rating = provider_ratings.iloc[-1]['Quality_Rating']
            m4.metric("Current Quality Rating", f"{int(latest_rating)} Star" if latest_rating > 0 else "Rated 0")
        else:
            m4.metric("Current Quality Rating", "Unrated")
            
        st.markdown("<br><hr>", unsafe_allow_html=True)
        
        # --- ROW 1: GAUGE AND QUALITY RATING ---
        top_left, top_right = st.columns(2) 
        risk_val = provider_data['Risk_Score'].values[0]
        
        with top_left:
            st.markdown("#### Probability of Closure")
            st.caption("Based on historical facility trends.")
            fig_g = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = risk_val,
                number = {'suffix': "%", 'font': {'size': 40}},
                gauge = {
                    'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkgray"},
                    'bar': {'color': "rgba(0,0,0,0.85)"},
                    'bgcolor': "white",
                    'borderwidth': 1,
                    'bordercolor': "lightgray",
                    'steps': [
                        {'range': [0, 30], 'color': "#619B8A"},  # Solid Green
                        {'range': [30, 70], 'color': "#FCCA46"},  # Solid Yellow
                        {'range': [70, 100], 'color': "#f35b04"}   # Solid Red
                    ]
                }
            ))
            fig_g.update_layout(margin=dict(l=20, r=20, t=20, b=20), height=250)
            st.plotly_chart(fig_g, use_container_width=True)

        with top_right:
            st.markdown("#### Quality Rating History")
            st.caption("Changes in quality rating since opening.")
            if not provider_ratings.empty and len(provider_ratings) > 1:
                fig_r = px.line(provider_ratings, x='Reference_Month_Year', y='Quality_Rating', markers=True)
                fig_r.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)", 
                    yaxis=dict(title="Rating Level", tickvals=[0,1,2,3], range=[-0.2, 3.2]),
                    xaxis=dict(title=""),
                    margin=dict(l=20, r=20, t=10, b=10),
                    height=220
                )
                st.plotly_chart(fig_r, use_container_width=True)
            elif len(provider_ratings) == 1:
                st.info("This facility only has one recorded rating score.")
            else:
                st.info("No rating history available for this facility.")
        
        # --- ROW 2: SHAP DECISION DRIVERS (FULL WIDTH) ---
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Model Decision Drivers")
        st.caption("What specific characteristics heavily influenced this facility's prediction score?")
        
        p_encoded = pd.get_dummies(df[df['ProviderNumber'] == selected_provider], columns=['Facility_Type', 'County', 'Region'])
        for col in model_cols:
            if col not in p_encoded.columns:
                p_encoded[col] = 0
        X_single = p_encoded[model_cols]
        
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_single)[0]
        
        shap_df = pd.DataFrame({
            'Feature_Raw': X_single.columns,
            'Impact': shap_values.values
        })
        
        shap_df = shap_df[shap_df['Impact'] != 0]
        shap_df['Abs_Impact'] = shap_df['Impact'].abs()
        shap_df = shap_df.sort_values('Abs_Impact', ascending=False).head(6) 
        
        shap_df['Feature'] = shap_df['Feature_Raw'].apply(translate_factor)
        
        shap_df['Color'] = shap_df['Impact'].apply(lambda x: '#f35b04' if x > 0 else '#619b8a')
        shap_df['Text_Label'] = shap_df['Impact'].apply(lambda x: "Increases Risk" if x > 0 else "Decreases Risk")
        shap_df = shap_df.sort_values('Impact', ascending=True) 
        
        fig_s = go.Figure(go.Bar(
            x=shap_df['Impact'],
            y=shap_df['Feature'],
            orientation='h',
            marker_color=shap_df['Color'],
            text=shap_df['Text_Label'],
            textposition='inside',
            insidetextanchor='middle'
        ))
        
        fig_s.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=True, gridcolor='#F0F0F0', showticklabels=False, title="", zeroline=True, zerolinecolor='black', zerolinewidth=1),
            yaxis=dict(title="", tickfont=dict(size=12)),
            margin=dict(l=10, r=10, t=10, b=10),
            height=350
        )
        st.plotly_chart(fig_s, use_container_width=True)
        # cd app
        # streamlit run app.py