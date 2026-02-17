"""
Point d'entrée FastAPI pour le backend de prédiction crypto.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
from routes import prediction_router
from services.model_service import ModelService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gestion du cycle de vie de l'application."""
    # Startup: charger le modèle
    model_service = ModelService()
    try:
        model_service.load_model()
        app.state.model_service = model_service
        print("✅ Modèle chargé avec succès")
    except Exception as e:
        print(f"⚠️  Erreur lors du chargement du modèle: {e}")
        app.state.model_service = None
    
    yield
    
    # Shutdown: cleanup si nécessaire
    print("Arrêt de l'application...")


app = FastAPI(
    title="Crypto Prediction API",
    description="API pour la prédiction directionnelle de cryptomonnaies",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware pour permettre les requêtes depuis Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, spécifier les origines autorisées
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inclure les routes
app.include_router(prediction_router.router, prefix="/api/v1", tags=["prediction"])


@app.get("/")
async def root():
    """Endpoint de santé."""
    return {
        "status": "ok",
        "message": "Crypto Prediction API",
        "model_loaded": app.state.model_service is not None
    }


@app.get("/health")
async def health():
    """Endpoint de santé détaillé."""
    return {
        "status": "healthy",
        "model_loaded": app.state.model_service is not None
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
