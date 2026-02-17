"""
Interface Streamlit pour visualiser les prédictions crypto.
"""

import streamlit as st
import requests
import pandas as pd
from datetime import datetime
import time
import plotly.graph_objects as go
import plotly.express as px


# Configuration
API_BASE_URL = "http://localhost:8000/api/v1"
REFRESH_INTERVAL = 60  # secondes


def fetch_latest_prediction():
    """Récupère la dernière prédiction depuis l'API."""
    try:
        response = requests.get(f"{API_BASE_URL}/predict/latest", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Erreur lors de la récupération: {e}")
        return None


def fetch_signal_history(limit: int = 50):
    """Récupère l'historique des signaux."""
    try:
        response = requests.get(f"{API_BASE_URL}/signals/history", params={"limit": limit}, timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Erreur lors de la récupération de l'historique: {e}")
        return []


def get_signal_color(signal: str) -> str:
    """Retourne la couleur associée au signal."""
    colors = {
        'LONG': '#00ff00',  # Vert
        'SHORT': '#ff0000',  # Rouge
        'NO_TRADE': '#808080'  # Gris
    }
    return colors.get(signal, '#000000')


def get_signal_emoji(signal: str) -> str:
    """Retourne l'emoji associé au signal."""
    emojis = {
        'LONG': '📈',
        'SHORT': '📉',
        'NO_TRADE': '⏸️'
    }
    return emojis.get(signal, '❓')


def main():
    """Fonction principale de l'application Streamlit."""
    st.set_page_config(
        page_title="Crypto Prediction Dashboard",
        page_icon="₿",
        layout="wide"
    )
    
    st.title("₿ Crypto Prediction Dashboard")
    st.markdown("**Système de prédiction directionnelle pour cryptomonnaies**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        auto_refresh = st.checkbox("Auto-refresh", value=True)
        refresh_interval = st.slider("Intervalle (secondes)", 10, 300, REFRESH_INTERVAL)
        
        if st.button("🔄 Rafraîchir maintenant"):
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 📊 Statut API")
        try:
            health_response = requests.get("http://localhost:8000/health", timeout=2)
            if health_response.status_code == 200:
                health_data = health_response.json()
                if health_data.get('model_loaded'):
                    st.success("✅ API connectée\n✅ Modèle chargé")
                else:
                    st.warning("✅ API connectée\n⚠️ Modèle non chargé")
            else:
                st.error("❌ API non disponible")
        except:
            st.error("❌ API non disponible")
    
    # Colonnes principales
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📈 Dernière Prédiction")
        
        # Récupérer la dernière prédiction
        prediction = fetch_latest_prediction()
        
        if prediction:
            # Afficher la probabilité
            prob = prediction['probability']
            signal = prediction['signal']
            timestamp = prediction.get('timestamp', datetime.now().isoformat())
            
            # Métrique principale
            st.metric(
                label="Probabilité",
                value=f"{prob:.2%}",
                delta=f"Signal: {signal}"
            )
            
            # Barre de probabilité
            st.progress(prob)
            
            # Signal avec couleur
            signal_color = get_signal_color(signal)
            signal_emoji = get_signal_emoji(signal)
            
            st.markdown(f"""
            <div style="text-align: center; padding: 20px; background-color: {signal_color}20; border-radius: 10px; border: 2px solid {signal_color};">
                <h2 style="color: {signal_color}; margin: 0;">
                    {signal_emoji} {signal}
                </h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Timestamp
            st.caption(f"Timestamp: {timestamp}")
            
            # Graphique de probabilité
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Probabilité (%)"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': signal_color},
                    'steps': [
                        {'range': [0, 40], 'color': "lightgray"},
                        {'range': [40, 60], 'color': "gray"},
                        {'range': [60, 100], 'color': "lightgreen"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 60
                    }
                }
            ))
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Impossible de récupérer la prédiction. Vérifiez que l'API est démarrée.")
    
    with col2:
        st.header("📊 Statistiques")
        
        if prediction:
            # Statistiques basiques
            st.metric("Signal actuel", signal)
            st.metric("Confiance", f"{prob:.1%}")
            
            # Zones de décision
            st.markdown("### 🎯 Zones de décision")
            st.markdown(f"""
            - **LONG**: proba > 60%
            - **SHORT**: proba < 40%
            - **NO TRADE**: 40% ≤ proba ≤ 60%
            """)
            
            # État actuel
            if prob > 0.6:
                st.success("✅ Zone LONG activée")
            elif prob < 0.4:
                st.error("❌ Zone SHORT activée")
            else:
                st.info("⏸️ Zone NO TRADE")
    
    # Historique des signaux
    st.header("📜 Historique des Signaux")
    
    history = fetch_signal_history(limit=50)
    
    if history:
        # Convertir en DataFrame
        df_history = pd.DataFrame(history)
        df_history['timestamp'] = pd.to_datetime(df_history['timestamp'])
        df_history = df_history.sort_values('timestamp', ascending=False)
        
        # Afficher le tableau
        st.dataframe(
            df_history[['timestamp', 'probability', 'signal']].style.format({
                'probability': '{:.2%}'
            }),
            use_container_width=True,
            height=300
        )
        
        # Graphique de l'historique
        fig_history = go.Figure()
        
        # Tracer la probabilité
        fig_history.add_trace(go.Scatter(
            x=df_history['timestamp'],
            y=df_history['probability'],
            mode='lines+markers',
            name='Probabilité',
            line=dict(color='blue', width=2),
            marker=dict(size=5)
        ))
        
        # Lignes de seuil
        fig_history.add_hline(y=0.6, line_dash="dash", line_color="green", annotation_text="LONG threshold")
        fig_history.add_hline(y=0.4, line_dash="dash", line_color="red", annotation_text="SHORT threshold")
        
        fig_history.update_layout(
            title="Évolution de la probabilité",
            xaxis_title="Temps",
            yaxis_title="Probabilité",
            height=400,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_history, use_container_width=True)
        
        # Statistiques sur l'historique
        col_stat1, col_stat2, col_stat3 = st.columns(3)
        
        with col_stat1:
            long_count = len(df_history[df_history['signal'] == 'LONG'])
            st.metric("Signaux LONG", long_count)
        
        with col_stat2:
            short_count = len(df_history[df_history['signal'] == 'SHORT'])
            st.metric("Signaux SHORT", short_count)
        
        with col_stat3:
            no_trade_count = len(df_history[df_history['signal'] == 'NO_TRADE'])
            st.metric("NO TRADE", no_trade_count)
    else:
        st.info("Aucun historique disponible pour le moment.")
    
    # Auto-refresh
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    main()
