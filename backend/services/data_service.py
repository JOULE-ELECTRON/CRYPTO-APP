"""
Service pour gérer les données OHLCV.
"""

import sys
from pathlib import Path
import pandas as pd
import requests
from typing import List, Dict

# Ajouter le dossier training au path pour les imports
sys.path.append(str(Path(__file__).parent.parent.parent / "training"))
from feature_engineering import FeatureEngineer


class DataService:
    """Service pour récupérer et préparer les données."""
    
    def __init__(self):
        """Initialise le service."""
        pass
    
    def get_latest_ohlcv(self, symbol: str = 'BTCUSDT', interval: str = '1m', limit: int = 100) -> List[Dict]:
        """
        Récupère les dernières données OHLCV depuis l'API Binance.
        
        Args:
            symbol: Symbole crypto (ex: BTCUSDT)
            interval: Intervalle (1m, 5m, etc.)
            limit: Nombre de bougies
            
        Returns:
            Liste de dictionnaires avec les données OHLCV
        """
        try:
            url = "https://api.binance.com/api/v3/klines"
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            # Convertir en format attendu
            ohlcv_list = []
            for candle in data:
                ohlcv_list.append({
                    'timestamp': pd.Timestamp(candle[0], unit='ms').isoformat(),
                    'open': float(candle[1]),
                    'high': float(candle[2]),
                    'low': float(candle[3]),
                    'close': float(candle[4]),
                    'volume': float(candle[5])
                })
            
            return ohlcv_list
            
        except Exception as e:
            raise Exception(f"Erreur lors de la récupération des données: {str(e)}")
    
    def prepare_features_from_ohlcv(self, ohlcv_data: List[Dict], window_size: int = 30) -> pd.DataFrame:
        """
        Prépare les features à partir des données OHLCV.
        
        Args:
            ohlcv_data: Liste de dictionnaires OHLCV
            window_size: Taille de la fenêtre
            
        Returns:
            DataFrame avec les features
        """
        if not ohlcv_data:
            raise ValueError("Aucune donnée OHLCV fournie")
        
        # Convertir en DataFrame
        df = pd.DataFrame(ohlcv_data)
        
        # Convertir timestamp
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # S'assurer que les colonnes sont dans le bon ordre
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Colonne '{col}' manquante")
        
        # Trier par timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Créer les features
        feature_engineer = FeatureEngineer(window_size=window_size)
        features = feature_engineer.create_features(df)
        
        return features
