"""
Routes pour les prédictions.
"""

from fastapi import APIRouter, HTTPException, Depends
from typing import List
from controllers.prediction_controller import PredictionController
from models.prediction_models import PredictionRequest, PredictionResponse, SignalHistoryResponse


router = APIRouter()


def get_prediction_controller():
    """Dependency pour obtenir le controller."""
    return PredictionController()


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, controller: PredictionController = Depends(get_prediction_controller)):
    """
    Effectue une prédiction sur les données OHLCV fournies.
    
    Args:
        request: Données OHLCV pour la prédiction
        controller: Controller de prédiction
        
    Returns:
        Prédiction avec probabilité et signal
    """
    try:
        result = await controller.predict(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction: {str(e)}")


@router.get("/predict/latest", response_model=PredictionResponse)
async def predict_latest(controller: PredictionController = Depends(get_prediction_controller)):
    """
    Récupère la dernière prédiction depuis l'API publique.
    
    Returns:
        Dernière prédiction
    """
    try:
        result = await controller.predict_latest()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la récupération: {str(e)}")


@router.get("/signals/history", response_model=List[SignalHistoryResponse])
async def get_signal_history(limit: int = 50, controller: PredictionController = Depends(get_prediction_controller)):
    """
    Récupère l'historique des signaux.
    
    Args:
        limit: Nombre maximum de signaux à retourner
        
    Returns:
        Liste des signaux historiques
    """
    try:
        history = await controller.get_signal_history(limit=limit)
        return history
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la récupération: {str(e)}")
