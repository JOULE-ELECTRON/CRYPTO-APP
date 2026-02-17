# 🚀 Guide de Démarrage Rapide

## Installation

```bash
pip install -r requirements.txt
```

## 1. Entraîner le Modèle

### Option A : Depuis l'API Binance (recommandé pour commencer)

```bash
python training/train_model.py --symbol BTCUSDT --model xgboost --window 30
```

### Option B : Depuis un fichier CSV

```bash
python training/train_model.py --data data/ohlcv_data.csv --model xgboost --window 30
```

Le modèle sera sauvegardé dans `models/crypto_model.pkl`

## 2. Démarrer le Backend

### Windows
```bash
start_backend.bat
```

### Linux/Mac
```bash
chmod +x start_backend.sh
./start_backend.sh
```

### Ou manuellement
```bash
cd backend
python main.py
```

Le backend sera accessible sur : http://localhost:8000

## 3. Démarrer le Frontend

Dans un **nouveau terminal** :

### Windows
```bash
start_frontend.bat
```

### Linux/Mac
```bash
chmod +x start_frontend.sh
./start_frontend.sh
```

### Ou manuellement
```bash
streamlit run frontend/app.py
```

Le frontend sera accessible sur : http://localhost:8501

## 4. Tester l'API

### Vérifier le statut
```bash
curl http://localhost:8000/health
```

### Obtenir une prédiction
```bash
curl http://localhost:8000/api/v1/predict/latest
```

### Voir l'historique
```bash
curl http://localhost:8000/api/v1/signals/history?limit=10
```

## 📝 Notes

- Assurez-vous d'avoir entraîné le modèle **avant** de démarrer le backend
- Le backend charge automatiquement le modèle au démarrage
- Si le modèle n'est pas trouvé, le backend démarrera quand même mais les prédictions échoueront
- Le frontend se rafraîchit automatiquement toutes les 60 secondes par défaut

## 🔧 Dépannage

### Erreur "Modèle non trouvé"
- Vérifiez que le fichier `models/crypto_model.pkl` existe
- Entraînez le modèle d'abord (étape 1)

### Erreur de connexion API
- Vérifiez que le backend est démarré (étape 2)
- Vérifiez l'URL dans `frontend/app.py` si vous changez le port

### Erreur d'import
- Assurez-vous d'être dans le bon répertoire
- Vérifiez que toutes les dépendances sont installées : `pip install -r requirements.txt`
