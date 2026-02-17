"""
Module de feature engineering pour les données OHLCV.
"""

import pandas as pd
import numpy as np
from typing import Optional


class FeatureEngineer:
    """Génère les features pour le modèle de prédiction."""
    
    def __init__(self, window_size: int = 30):
        """
        Initialise le feature engineer.
        
        Args:
            window_size: Taille de la fenêtre glissante (défaut: 30 minutes)
        """
        self.window_size = window_size
    
    def calculate_returns(self, prices: pd.Series) -> pd.Series:
        """Calcule les returns (variation en pourcentage)."""
        return prices.pct_change()
    
    def calculate_green_candle_percentage(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule le pourcentage de bougies vertes dans la fenêtre.
        
        Args:
            df: DataFrame avec colonnes open, close
            
        Returns:
            Série avec le pourcentage de bougies vertes
        """
        is_green = (df['close'] > df['open']).astype(int)
        return is_green.rolling(window=self.window_size, min_periods=1).mean()
    
    def calculate_max_streak(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule la séquence maximale de bougies vertes dans la fenêtre.
        
        Args:
            df: DataFrame avec colonnes open, close
            
        Returns:
            Série avec le streak max
        """
        is_green = (df['close'] > df['open']).astype(int)
        
        def max_streak_in_window(series):
            if len(series) == 0:
                return 0
            max_streak = 0
            current_streak = 0
            for val in series:
                if val == 1:
                    current_streak += 1
                    max_streak = max(max_streak, current_streak)
                else:
                    current_streak = 0
            return max_streak
        
        return is_green.rolling(window=self.window_size, min_periods=1).apply(
            max_streak_in_window, raw=True
        )
    
    def calculate_cumulative_returns(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule les returns cumulés sur la fenêtre.
        
        Args:
            df: DataFrame avec colonne close
            
        Returns:
            Série avec les returns cumulés
        """
        returns = self.calculate_returns(df['close'])
        return returns.rolling(window=self.window_size, min_periods=1).sum()
    
    def calculate_volatility(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule la volatilité (écart-type) des returns sur la fenêtre.
        
        Args:
            df: DataFrame avec colonne close
            
        Returns:
            Série avec la volatilité
        """
        returns = self.calculate_returns(df['close'])
        return returns.rolling(window=self.window_size, min_periods=1).std()
    
    def calculate_average_range(self, df: pd.DataFrame) -> pd.Series:
        """
        Calcule le range moyen (high - low) sur la fenêtre.
        
        Args:
            df: DataFrame avec colonnes high, low
            
        Returns:
            Série avec le range moyen
        """
        candle_range = df['high'] - df['low']
        return candle_range.rolling(window=self.window_size, min_periods=1).mean()
    
    def calculate_ema_ratio(self, df: pd.DataFrame, short_period: int = 5, long_period: int = 20) -> pd.Series:
        """
        Calcule le ratio EMA courte / EMA longue.
        
        Args:
            df: DataFrame avec colonne close
            short_period: Période EMA courte (défaut: 5)
            long_period: Période EMA longue (défaut: 20)
            
        Returns:
            Série avec le ratio EMA
        """
        ema_short = df['close'].ewm(span=short_period, adjust=False).mean()
        ema_long = df['close'].ewm(span=long_period, adjust=False).mean()
        
        # Éviter division par zéro
        ratio = ema_short / (ema_long + 1e-10)
        return ratio
    
    def calculate_volatility_regime(self, df: pd.DataFrame, threshold_percentile: float = 0.7) -> pd.Series:
        """
        Indicateur de régime de volatilité (1 = vol élevée, 0 = vol faible).
        
        Args:
            df: DataFrame avec colonne close
            threshold_percentile: Percentile pour définir le seuil (défaut: 0.7)
            
        Returns:
            Série avec l'indicateur de régime (0 ou 1)
        """
        volatility = self.calculate_volatility(df)
        
        # Calculer le seuil basé sur le percentile
        threshold = volatility.rolling(window=self.window_size * 10, min_periods=1).quantile(threshold_percentile)
        
        # Régime élevé si volatilité > seuil
        regime = (volatility > threshold).astype(int)
        return regime
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée toutes les features pour le modèle.
        
        Args:
            df: DataFrame avec colonnes OHLCV
            
        Returns:
            DataFrame avec toutes les features
        """
        features_df = pd.DataFrame(index=df.index)
        
        # 1. Pourcentage de bougies vertes
        features_df['green_candle_pct'] = self.calculate_green_candle_percentage(df)
        
        # 2. Streak max
        features_df['max_streak'] = self.calculate_max_streak(df)
        
        # 3. Returns cumulés
        features_df['cumulative_returns'] = self.calculate_cumulative_returns(df)
        
        # 4. Volatilité
        features_df['volatility'] = self.calculate_volatility(df)
        
        # 5. Range moyen
        features_df['avg_range'] = self.calculate_average_range(df)
        
        # 6. Ratio EMA courte/longue
        features_df['ema_ratio'] = self.calculate_ema_ratio(df)
        
        # 7. Indicateur de régime de volatilité
        features_df['volatility_regime'] = self.calculate_volatility_regime(df)
        
        # Features additionnelles utiles
        features_df['current_return'] = self.calculate_returns(df['close'])
        features_df['volume_ratio'] = df['volume'] / df['volume'].rolling(window=self.window_size, min_periods=1).mean()
        
        # Remplacer les infinis et NaN
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.ffill().fillna(0)
        
        return features_df
