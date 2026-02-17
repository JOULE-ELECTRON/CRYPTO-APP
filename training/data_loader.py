"""
Module de chargement et préparation des données OHLCV.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple
from pathlib import Path


class DataLoader:
    """Charge et prépare les données OHLCV pour l'entraînement."""
    
    def __init__(self, data_path: Optional[str] = None):
        """
        Initialise le chargeur de données.
        
        Args:
            data_path: Chemin vers le fichier CSV ou None pour utiliser une API
        """
        self.data_path = data_path
        self.data: Optional[pd.DataFrame] = None
    
    def load_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        Charge les données depuis un fichier CSV.
        
        Args:
            file_path: Chemin vers le fichier CSV
            
        Returns:
            DataFrame avec colonnes: timestamp, open, high, low, close, volume
        """
        df = pd.read_csv(file_path)
        
        # Normaliser les noms de colonnes
        df.columns = df.columns.str.lower()
        
        # Convertir timestamp en datetime si nécessaire
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        elif 'time' in df.columns:
            df['timestamp'] = pd.to_datetime(df['time'])
            df = df.rename(columns={'time': 'timestamp'})
        
        # S'assurer que les colonnes OHLCV existent
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Colonne '{col}' manquante dans le CSV")
        
        # Trier par timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        self.data = df
        return df
    
    def load_from_api(self, symbol: str = 'BTCUSDT', interval: str = '1m', limit: int = 1000):
        """
        Charge les données depuis une API publique (ex: Binance).
        
        Args:
            symbol: Paire de trading (ex: BTCUSDT)
            interval: Intervalle (1m, 5m, etc.)
            limit: Nombre de bougies à récupérer
            
        Returns:
            DataFrame avec les données OHLCV
        """
        try:
            import requests
            
            # API Binance publique
            url = f"https://api.binance.com/api/v3/klines"
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            # Convertir en DataFrame
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_volume', 'trades', 'taker_buy_base',
                'taker_buy_quote', 'ignore'
            ])
            
            # Convertir les types
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            for col in ['open', 'high', 'low', 'close', 'volume']:
                df[col] = df[col].astype(float)
            
            # Garder seulement les colonnes nécessaires
            df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']]
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            self.data = df
            return df
            
        except ImportError:
            raise ImportError("La bibliothèque 'requests' est requise pour charger depuis l'API")
        except Exception as e:
            raise Exception(f"Erreur lors du chargement depuis l'API: {str(e)}")
    
    def create_target(self, window_size: int = 5) -> pd.Series:
        """
        Crée la variable cible: y=1 si majorité de bougies vertes sur les N prochaines minutes.
        
        Args:
            window_size: Nombre de bougies futures à considérer (défaut: 5)
            
        Returns:
            Série avec les labels (1 ou 0)
        """
        if self.data is None:
            raise ValueError("Aucune donnée chargée. Utilisez load_from_csv() ou load_from_api() d'abord.")
        
        df = self.data.copy()
        
        # Calculer si chaque bougie est verte (close > open)
        df['is_green'] = (df['close'] > df['open']).astype(int)
        
        # Pour chaque bougie, regarder les N prochaines bougies
        target = []
        for i in range(len(df)):
            if i + window_size >= len(df):
                # Pas assez de données futures
                target.append(np.nan)
            else:
                # Compter les bougies vertes dans la fenêtre future
                future_greens = df['is_green'].iloc[i+1:i+window_size+1].sum()
                # y=1 si majorité (>= window_size/2)
                target.append(1 if future_greens >= window_size / 2 else 0)
        
        return pd.Series(target, name='target')
    
    def prepare_data(self, window_size: int = 30, target_window: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prépare les données avec fenêtre glissante et target.
        
        Args:
            window_size: Taille de la fenêtre glissante (défaut: 30 minutes)
            target_window: Nombre de bougies futures pour la cible (défaut: 5)
            
        Returns:
            Tuple (features_df, target_series)
        """
        if self.data is None:
            raise ValueError("Aucune donnée chargée.")
        
        # Créer la target
        target = self.create_target(target_window)
        
        # Filtrer les lignes où target est NaN
        valid_indices = ~target.isna()
        df_valid = self.data[valid_indices].copy()
        target_valid = target[valid_indices].copy()
        
        return df_valid, target_valid
