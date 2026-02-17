# Crypto Prediction System

Système de prédiction directionnelle pour cryptomonnaies (paper trading uniquement).

## 📋 Description

Ce projet implémente un système complet de prédiction directionnelle pour les cryptomonnaies avec :
- **Feature engineering** : extraction de features techniques depuis les données OHLCV
- **Modèles ML** : XGBoost ou Logistic Regression
- **API Backend** : FastAPI avec architecture modulaire
- **Interface Web** : Dashboard Streamlit pour visualisation

## 🏗️ Structure du Projet

```
Crypto-prediction/
├── data/                    # Données CSV (optionnel)
├── models/                  # Modèles sauvegardés
├── training/                # Code d'entraînement
│   ├── train_model.py      # Script principal d'entraînement
│   ├── feature_engineering.py
│   └── data_loader.py
├── backend/                 # FastAPI Backend
│   ├── main.py             # Point d'entrée FastAPI
│   ├── routes/             # Routes API
│   ├── controllers/        # Controllers
│   ├── services/           # Services métier
│   └── models/             # Modèles Pydantic
├── frontend/               # Streamlit Frontend
│   └── app.py
└── requirements.txt
```

## 🚀 Installation

1. **Cloner le projet** (si applicable)

2. **Installer les dépendances** :
```bash
pip install -r requirements.txt
```

## 📊 Entraînement du Modèle

### Option 1 : Depuis l'API publique (Binance)

```bash
python training/train_model.py --symbol BTCUSDT --model xgboost --window 30 --output models/crypto_model.pkl
```

### Option 2 : Depuis un fichier CSV

```bash
python training/train_model.py --data data/ohlcv_data.csv --model xgboost --window 30 --output models/crypto_model.pkl
```

### Options disponibles :

- `--data` : Chemin vers fichier CSV (optionnel)
- `--symbol` : Symbole crypto pour API (défaut: BTCUSDT)
- `--model` : Type de modèle (`xgboost` ou `logistic`, défaut: xgboost)
- `--window` : Taille de la fenêtre glissante (défaut: 30)
- `--output` : Chemin de sortie du modèle (défaut: models/crypto_model.pkl)
- `--walk-forward` : Utiliser walk-forward validation

### Exemple avec walk-forward validation :

```bash
python training/train_model.py --symbol BTCUSDT --model xgboost --walk-forward
```

## 🔧 Démarrage du Backend

```bash
cd backend
python main.py
```

Ou avec uvicorn directement :

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

L'API sera disponible sur : `http://localhost:8000`

### Endpoints disponibles :

- `GET /` : Statut de l'API
- `GET /health` : Santé de l'API
- `POST /api/v1/predict` : Prédiction sur données OHLCV fournies
- `GET /api/v1/predict/latest` : Dernière prédiction depuis l'API publique
- `GET /api/v1/signals/history` : Historique des signaux

## 🎨 Démarrage du Frontend

Dans un nouveau terminal :

```bash
streamlit run frontend/app.py
```

L'interface sera disponible sur : `http://localhost:8501`

## 📈 Features Extraites

Le système extrait les features suivantes :

1. **Pourcentage de bougies vertes** : Ratio de bougies haussières dans la fenêtre
2. **Streak max** : Séquence maximale de bougies vertes consécutives
3. **Returns cumulés** : Somme des returns sur la fenêtre
4. **Volatilité** : Écart-type des returns
5. **Range moyen** : Moyenne des ranges (high - low)
6. **Ratio EMA** : Ratio EMA courte (5) / EMA longue (20)
7. **Régime de volatilité** : Indicateur binaire (vol élevée/faible)
8. **Return actuel** : Return de la bougie courante
9. **Ratio de volume** : Volume actuel / volume moyen

## 🎯 Stratégie de Trading

Les signaux sont générés selon :

- **LONG** : probabilité > 0.6
- **SHORT** : probabilité < 0.4
- **NO TRADE** : 0.4 ≤ probabilité ≤ 0.6

## 📝 Format des Données CSV

Si vous utilisez un fichier CSV, il doit contenir les colonnes suivantes :

```csv
timestamp,open,high,low,close,volume
2024-01-01 12:00:00,50000.0,50100.0,49900.0,50050.0,100.5
```

## 🔍 Variables Cibles

La variable cible est définie comme :
- **y = 1** : Si majorité de bougies vertes sur les 5 prochaines minutes
- **y = 0** : Sinon

## 📊 Évaluation

Le système calcule :
- **Accuracy** : Précision globale
- **Precision** : Précision sur les trades pris
- **Walk-forward validation** : Validation temporelle robuste

## ⚠️ Avertissement

Ce système est conçu uniquement pour le **paper trading** et l'apprentissage. Ne pas utiliser avec de l'argent réel sans validation approfondie.

## 🛠️ Développement

### Structure Backend

- **routes/** : Définition des endpoints API
- **controllers/** : Logique de contrôle des requêtes
- **services/** : Services métier (modèle, données, signaux)
- **models/** : Modèles Pydantic pour validation

### Améliorations possibles

- Ajout de plus de features techniques
- Optimisation des hyperparamètres
- Backtesting plus avancé
- Gestion de portefeuille simulé
- Alertes et notifications

## 📄 Licence

Ce projet est fourni à des fins éducatives.
