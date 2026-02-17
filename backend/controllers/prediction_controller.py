"""
Controller pour gérer les prédictions.
"""

from typing import List
from models.prediction_models import PredictionRequest, PredictionResponse, SignalHistoryResponse
from services.model_service import ModelService
from services.data_service import DataService
from services.signal_service import SignalService


class PredictionController:
    """Controller pour les prédictions."""
    
    def __init__(self):
        """Initialise le controller avec les services."""
        self.model_service = ModelService()
        self.data_service = DataService()
        self.signal_service = SignalService()
        
        # Charger le modèle si pas déjà chargé
        if not self.model_service.is_model_loaded():
            try:
                self.model_service.load_model()
            except Exception as e:
                print(f"⚠️  Erreur lors du chargement du modèle: {e}")
    
    async def predict(self, request: PredictionRequest) -> PredictionResponse:
        """
        Effectue une prédiction sur les données fournies.
        
        Args:
            request: Données OHLCV
            
        Returns:
            Prédiction avec probabilité et signal
        """
        if not self.model_service.is_model_loaded():
            raise Exception("Modèle non chargé. Veuillez entraîner le modèle d'abord.")
        
        # Préparer les features
        features = self.data_service.prepare_features_from_ohlcv(
            request.data,
            window_size=self.model_service.get_window_size()
        )
        
        # Prédire
        probability = self.model_service.predict_proba(features)
        signal = self.signal_service.get_signal(probability)
        
        # Sauvegarder dans l'historique
        self.signal_service.save_signal(
            timestamp=request.data[-1]['timestamp'] if request.data else None,
            probability=probability,
            signal=signal
        )
        
        return PredictionResponse(
            probability=probability,
            signal=signal,
            timestamp=request.data[-1]['timestamp'] if request.data else None
        )
    
    async def predict_latest(self, symbol: str = 'BTCUSDT') -> PredictionResponse:
        """
        Récupère les dernières données et fait une prédiction.
        
        Args:
            symbol: Symbole crypto (défaut: BTCUSDT)
            
        Returns:
            Prédiction sur les dernières données
        """
        if not self.model_service.is_model_loaded():
            raise Exception("Modèle non chargé.")
        
        # Récupérer les dernières données
        ohlcv_data = self.data_service.get_latest_ohlcv(
            symbol=symbol,
            limit=self.model_service.get_window_size() + 5
        )
        
        # Créer la requête
        request = PredictionRequest(data=ohlcv_data)
        
        # Prédire
        return await self.predict(request)
    
    async def get_signal_history(self, limit: int = 50) -> List[SignalHistoryResponse]:
        """
        Récupère l'historique des signaux.
        
        Args:
            limit: Nombre maximum de signaux
            
        Returns:
            Liste des signaux historiques
        """
        history = self.signal_service.get_history(limit=limit)
        return [
            SignalHistoryResponse(
                timestamp=item['timestamp'],
                probability=item['probability'],
                signal=item['signal']
            )
            for item in history
        ]
