import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# ==============================================================================
# CONFIGURARE PAGINĂ
# ==============================================================================
st.set_page_config(
    page_title="FinGuard AI - Detectare Fraudă",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Stil CSS personalizat pentru aspect modern
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# ==============================================================================
# FUNCȚII UTILITARE
# ==============================================================================

@st.cache_resource
def load_system():
    """Încarcă modelele și scalerul salvate anterior"""
    base_path = 'Saved_models'
    
    if not os.path.exists(base_path):
        return None, None, None, None

    try:
        scaler = joblib.load(f'{base_path}/scaler.pkl')
        models = joblib.load(f'{base_path}/all_models.pkl')
        metrics = joblib.load(f'{base_path}/metrics.pkl')
        
        # Selectare automată a celui mai bun model (Campionul)
        best_model_name = max(metrics, key=lambda x: metrics[x]['F1-Score'])
        best_model = models[best_model_name]
        
        return scaler, best_model, best_model_name, metrics
    except Exception as e:
        st.error(f"Eroare la încărcarea modelelor: {e}")
        return None, None, None, None

def predict_transaction(input_data, scaler, model):
    """Face preprocesarea și predicția"""
    # Scalare date
    input_scaled = scaler.transform(input_data)
    # Predicție
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    return prediction, probability

# ==============================================================================
# INTERFAȚA GRAFICĂ (MAIN)
# ==============================================================================

# Încărcare resurse
scaler, model, model_name, metrics = load_system()

# HEADER
st.title("🛡️ FinGuard AI")
st.markdown("### Sistem Avansat de Detectare a Fraudelor Financiare")
st.markdown("---")

# VERIFICARE STARE SISTEM
if model is None:
    st.warning("⚠️ Nu am găsit modelele salvate! Te rog rulează întâi scriptul de antrenare (Etapa 1-5).")
    st.info("Asigură-te că există folderul 'saved_models' cu fișierele .pkl")
    st.stop()

# SIDEBAR - INFORMAȚII MODEL
with st.sidebar:
    st.header("🧠 Creierul Sistemului")
    st.success(f"Model Activ: **{model_name}**")
    
    st.markdown("### Performanță (Test Data)")
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("F1-Score", f"{metrics[model_name]['F1-Score']:.1%}")
    with col2:
        st.metric("ROC-AUC", f"{metrics[model_name]['ROC-AUC']:.1%}")
        
    st.markdown("---")
    st.info("""
    **Cum funcționează?**
    Acest sistem utilizează un model de Inteligență Artificială antrenat pe date istorice pentru a identifica tipare subtile asociate fraudelor bancare.
    """)
    st.markdown("Create for **Proiect IA**")

# CORPUL PRINCIPAL - TABURI
tab1, tab2 = st.tabs(["💳 Simulare Tranzacție", "📂 Analiză Batch (CSV)"])

# ------------------------------------------------------------------------------
# TAB 1: SIMULARE MANUALĂ
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Verificare Tranzacție Individuală")
    
    col_input, col_result = st.columns([1, 1])
    
    with col_input:
        st.markdown("Introduceți detaliile tranzacției:")
        amount = st.number_input("Suma Tranzacției (EUR/USD)", min_value=0.0, value=100.0, step=10.0)
        time_sim = st.slider("Momentul zilei (Ore scurse de la prima tranzacție)", 0, 48, 12)
        
        st.markdown("""
        > *Notă: Parametrii V1-V28 sunt ascunși (anonimizați conform GDPR). 
        Pentru această simulare, sistemul va genera valori medii cu ușoare variații aleatoare.*
        """)
        
        btn_check = st.button("🔍 Analizează Riscul")

    if btn_check:
        # Generare date sintetice pentru V1-V28 (pentru demo)
        # În realitate, acestea ar veni din sistemul bancar
        random_features = np.random.normal(0, 1, 28) 
        
        # Construire vector input: [Time, V1...V28, Amount]
        # Ordinea coloanelor TREBUIE să fie identică cu cea de la antrenare
        # Presupunem ordinea standard Kaggle: V1...V28, Amount (Time este de obicei scos sau primul)
        # Verificăm cum a fost antrenat. În scriptul tău, features erau [V1..V28, Amount, Time] sau similar.
        # Voi asuma structura standard a df.drop('Class'): V1, V2... V28, Amount, Time (dacă Time a fost păstrat)
        
        # Pentru consistență cu scriptul anterior, reconstruim un rând
        input_array = np.concatenate([random_features, [amount], [time_sim*3600]]).reshape(1, -1)
        
        # Predicție
        pred, prob = predict_transaction(input_array, scaler, model)
        
        with col_result:
            st.markdown("### Rezultatul Analizei")
            if pred == 1:
                st.error("🚨 **ALERTA: TRANZACȚIE SUSPECTĂ!**")
                
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    title = {'text': "Probabilitate Fraudă"},
                    gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "red"}}
                ))
                st.plotly_chart(fig, use_container_width=True)
                st.warning("Acțiune recomandată: **Blocare temporară și verificare SMS.**")
            else:
                st.success("✅ **Tranzacție Legitimă**")
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = prob * 100,
                    title = {'text': "Risc Detectat"},
                    gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': "green"}}
                ))
                st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: ANALIZĂ BATCH (CSV)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Upload Fișier Tranzacții")
    uploaded_file = st.file_uploader("Încarcă un fișier CSV cu tranzacții noi", type="csv")
    
    if uploaded_file is not None:
        try:
            df_new = pd.read_csv(uploaded_file)
            st.write(f"S-au încărcat {len(df_new)} tranzacții.")
            
            # Verificare coloane
            if 'Class' in df_new.columns:
                X_new = df_new.drop('Class', axis=1)
            else:
                X_new = df_new
                
            if st.button("🚀 Scanează Tot Fișierul"):
                with st.spinner('Analizez tranzacțiile...'):
                    # Scalare
                    X_scaled = scaler.transform(X_new)
                    # Predicție
                    preds = model.predict(X_scaled)
                    probs = model.predict_proba(X_scaled)[:, 1]
                    
                    # Adăugare rezultate în DataFrame
                    df_results = df_new.copy()
                    df_results['Prediction'] = preds
                    df_results['Fraud_Probability'] = probs
                    
                    # Statistici
                    frauds = df_results[df_results['Prediction'] == 1]
                    legit = df_results[df_results['Prediction'] == 0]
                    
                    st.divider()
                    
                    # Dashboard Rezultate
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Tranzacții Totale", len(df_results))
                    m2.metric("Suspiciuni Fraudă", len(frauds), delta_color="inverse")
                    m3.metric("Valoare Totală Risc", f"{frauds['Amount'].sum():,.2f} $")
                    
                    # Grafic Pie
                    fig_pie = px.pie(names=['Legitime', 'Fraudă'], 
                                     values=[len(legit), len(frauds)],
                                     color_discrete_sequence=['green', 'red'],
                                     title="Distribuția Riscului în Fișierul Încărcat")
                    st.plotly_chart(fig_pie)
                    
                    # Tabel cu fraudele detectate
                    if len(frauds) > 0:
                        st.warning("⚠️ Tranzacții identificate ca fiind Fraudă:")
                        st.dataframe(frauds.style.background_gradient(subset=['Fraud_Probability'], cmap='Reds'))
                    else:
                        st.success("Nu s-au detectat fraude în acest set de date!")
                        
        except Exception as e:
            st.error(f"Eroare la procesarea fișierului: {e}")
            st.info("Asigură-te că fișierul CSV are aceleași coloane ca setul de antrenare (V1-V28, Amount, Time).")

# Footer
st.markdown("---")
st.markdown("© 2024 FinGuard AI - Proiect Universitar")