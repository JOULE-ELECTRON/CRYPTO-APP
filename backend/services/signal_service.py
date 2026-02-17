"""
Service pour gérer les signaux de trading.
"""

from typing import List, Dict, Optional
from datetime import datetime
from collections import deque
import json
from pathlib import Path


class SignalService:
    """Service pour gérer les signaux et leur historique."""
    
    def __init__(self, history_file: str = "data/signal_history.json", max_history: int = 1000):
        """
        Initialise le service.
        
        Args:
            history_file: Fichier pour sauvegarder l'historique
            max_history: Nombre maximum d'entrées en mémoire
        """
        self.history_file = history_file
        self.max_history = max_history
        self.history: deque = deque(maxlen=max_history)
        self._load_history()
    
    def get_signal(self, probability: float, long_threshold: float = 0.6, short_threshold: float = 0.4) -> str:
        """
        Détermine le signal basé sur la probabilité.
        
        Args:
            probability: Probabilité prédite (0-1)
            long_threshold: Seuil pour signal LONG (défaut: 0.6)
            short_threshold: Seuil pour signal SHORT (défaut: 0.4)
            
        Returns:
            Signal: 'LONG', 'SHORT', ou 'NO_TRADE'
        """
        if probability > long_threshold:
            return 'LONG'
        elif probability < short_threshold:
            return 'SHORT'
        else:
            return 'NO_TRADE'
    
    def save_signal(self, probability: float, signal: str, timestamp: Optional[str] = None):
        """
        Sauvegarde un signal dans l'historique.
        
        Args:
            probability: Probabilité
            signal: Signal (LONG/SHORT/NO_TRADE)
            timestamp: Timestamp (optionnel, utilise maintenant si None)
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()
        
        entry = {
            'timestamp': timestamp,
            'probability': float(probability),
            'signal': signal
        }
        
        self.history.append(entry)
        self._save_history()
    
    def get_history(self, limit: int = 50) -> List[Dict]:
        """
        Récupère l'historique des signaux.
        
        Args:
            limit: Nombre maximum de signaux à retourner
            
        Returns:
            Liste des signaux (les plus récents en premier)
        """
        history_list = list(self.history)
        # Retourner les plus récents en premier
        history_list.reverse()
        return history_list[:limit]
    
    def _load_history(self):
        """Charge l'historique depuis le fichier."""
        path = Path(self.history_file)
        if path.exists():
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                    self.history = deque(data[-self.max_history:], maxlen=self.max_history)
            except Exception as e:
                print(f"⚠️  Erreur lors du chargement de l'historique: {e}")
                self.history = deque(maxlen=self.max_history)
        else:
            # Créer le dossier si nécessaire
            path.parent.mkdir(parents=True, exist_ok=True)
    
    def _save_history(self):
        """Sauvegarde l'historique dans le fichier."""
        try:
            path = Path(self.history_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(path, 'w') as f:
                json.dump(list(self.history), f, indent=2)
        except Exception as e:
            print(f"⚠️  Erreur lors de la sauvegarde de l'historique: {e}")
