"""
Service pour gérer le modèle de prédiction.
"""

import pickle
import sys
from pathlib import Path
from typing import Optional, List, Dict
import pandas as pd
import numpy as np

# Ajouter le dossier training au path pour les imports
sys.path.append(str(Path(__file__).parent.parent.parent / "training"))
from feature_engineering import FeatureEngineer


class ModelService:
    """Service pour charger et utiliser le modèle."""
    
    def __init__(self, model_path: str = "models/crypto_model.pkl"):
        """
        Initialise le service.
        
        Args:
            model_path: Chemin vers le modèle sauvegardé
        """
        self.model_path = model_path
        self.model: Optional[object] = None
        self.model_type: Optional[str] = None
        self.window_size: int = 30
        self.feature_names: Optional[List[str]] = None
        self.feature_engineer: Optional[FeatureEngineer] = None
    
    def load_model(self, model_path: Optional[str] = None):
        """
        Charge le modèle depuis le fichier.
        
        Args:
            model_path: Chemin vers le modèle (optionnel, utilise self.model_path si None)
        """
        path = model_path or self.model_path
        
        if not Path(path).exists():
            raise FileNotFoundError(f"Modèle non trouvé: {path}")
        
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.model_type = model_data.get('model_type', 'unknown')
        self.window_size = model_data.get('window_size', 30)
        self.feature_names = model_data.get('feature_names', [])
        self.feature_engineer = FeatureEngineer(window_size=self.window_size)
        
        print(f"✅ Modèle chargé: {self.model_type}, window_size={self.window_size}")
    
    def is_model_loaded(self) -> bool:
        """Vérifie si le modèle est chargé."""
        return self.model is not None
    
    def get_window_size(self) -> int:
        """Retourne la taille de la fenêtre."""
        return self.window_size
    
    def predict_proba(self, features: pd.DataFrame) -> float:
        """
        Prédit la probabilité pour les features données.
        
        Args:
            features: DataFrame avec les features
            
        Returns:
            Probabilité (entre 0 et 1)
        """
        if not self.is_model_loaded():
            raise ValueError("Modèle non chargé")
        
        # S'assurer que les features sont dans le bon ordre
        if self.feature_names:
            # Prendre seulement la dernière ligne (dernière fenêtre)
            if len(features) > 0:
                features = features[self.feature_names].iloc[[-1]]
            else:
                raise ValueError("Aucune feature disponible")
        
        # Prédire
        proba = self.model.predict_proba(features)[0, 1]
        return float(proba)
    
    def predict(self, features: pd.DataFrame) -> int:
        """
        Prédit la classe (0 ou 1) pour les features données.
        
        Args:
            features: DataFrame avec les features
            
        Returns:
            Classe prédite (0 ou 1)
        """
        if not self.is_model_loaded():
            raise ValueError("Modèle non chargé")
        
        if self.feature_names:
            if len(features) > 0:
                features = features[self.feature_names].iloc[[-1]]
            else:
                raise ValueError("Aucune feature disponible")
        
        prediction = self.model.predict(features)[0]
        return int(prediction)
