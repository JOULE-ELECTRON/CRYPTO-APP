"""
Modèles Pydantic pour les requêtes et réponses API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class OHLCVData(BaseModel):
    """Modèle pour une bougie OHLCV."""
    timestamp: str
    open: float = Field(..., gt=0, description="Prix d'ouverture")
    high: float = Field(..., gt=0, description="Prix le plus haut")
    low: float = Field(..., gt=0, description="Prix le plus bas")
    close: float = Field(..., gt=0, description="Prix de clôture")
    volume: float = Field(..., ge=0, description="Volume")
    
    class Config:
        json_schema_extra = {
            "example": {
                "timestamp": "2024-01-01T12:00:00",
                "open": 50000.0,
                "high": 50100.0,
                "low": 49900.0,
                "close": 50050.0,
                "volume": 100.5
            }
        }


class PredictionRequest(BaseModel):
    """Requête pour une prédiction."""
    data: List[dict] = Field(..., description="Liste des données OHLCV")
    
    class Config:
        json_schema_extra = {
            "example": {
                "data": [
                    {
                        "timestamp": "2024-01-01T12:00:00",
                        "open": 50000.0,
                        "high": 50100.0,
                        "low": 49900.0,
                        "close": 50050.0,
                        "volume": 100.5
                    }
                ]
            }
        }


class PredictionResponse(BaseModel):
    """Réponse avec la prédiction."""
    probability: float = Field(..., ge=0, le=1, description="Probabilité prédite")
    signal: str = Field(..., description="Signal: LONG, SHORT, ou NO_TRADE")
    timestamp: Optional[str] = Field(None, description="Timestamp de la prédiction")
    
    class Config:
        json_schema_extra = {
            "example": {
                "probability": 0.75,
                "signal": "LONG",
                "timestamp": "2024-01-01T12:00:00"
            }
        }


class SignalHistoryResponse(BaseModel):
    """Réponse pour un signal historique."""
    timestamp: str
    probability: float
    signal: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "timestamp": "2024-01-01T12:00:00",
                "probability": 0.75,
                "signal": "LONG"
            }
        }
