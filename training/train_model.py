"""
Script d'entraînement du modèle de prédiction directionnelle.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from typing import Optional, Tuple
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, classification_report
import xgboost as xgb
from data_loader import DataLoader
from feature_engineering import FeatureEngineer


class ModelTrainer:
    """Classe pour entraîner et évaluer le modèle de prédiction."""
    
    def __init__(self, model_type: str = 'xgboost', window_size: int = 30):
        """
        Initialise le trainer.
        
        Args:
            model_type: Type de modèle ('xgboost' ou 'logistic')
            window_size: Taille de la fenêtre glissante
        """
        self.model_type = model_type
        self.window_size = window_size
        self.model = None
        self.feature_engineer = FeatureEngineer(window_size=window_size)
        self.feature_names = None
    
    def _create_model(self):
        """Crée le modèle selon le type spécifié."""
        if self.model_type == 'xgboost':
            self.model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss'
            )
        elif self.model_type == 'logistic':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42,
                solver='lbfgs'
            )
        else:
            raise ValueError(f"Type de modèle non supporté: {self.model_type}")
    
    def train(self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> dict:
        """
        Entraîne le modèle avec walk-forward validation.
        
        Args:
            X: Features
            y: Target
            test_size: Proportion des données pour le test
            
        Returns:
            Dictionnaire avec les métriques d'évaluation
        """
        if self.model is None:
            self._create_model()
        
        # Séparer train/test temporellement
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        # Entraîner
        print(f"Entraînement sur {len(X_train)} échantillons...")
        self.model.fit(X_train, y_train)
        
        # Prédictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Métriques
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Sauvegarder les noms de features
        self.feature_names = list(X.columns)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'classification_report': report,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'y_pred_proba': y_pred_proba,
            'y_test': y_test.values,
            'y_pred': y_pred
        }
        
        print(f"\n=== Résultats ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        return metrics
    
    def walk_forward_validation(self, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> dict:
        """
        Effectue une validation walk-forward.
        
        Args:
            X: Features
            y: Target
            n_splits: Nombre de splits pour TimeSeriesSplit
            
        Returns:
            Dictionnaire avec les métriques agrégées
        """
        if self.model is None:
            self._create_model()
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        accuracies = []
        precisions = []
        all_predictions = []
        all_probas = []
        all_targets = []
        
        print(f"Walk-forward validation avec {n_splits} splits...")
        
        for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            # Entraîner sur ce fold
            model_fold = self._create_model_instance()
            model_fold.fit(X_train, y_train)
            
            # Prédire
            y_pred = model_fold.predict(X_test)
            y_pred_proba = model_fold.predict_proba(X_test)[:, 1]
            
            # Métriques
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            
            accuracies.append(acc)
            precisions.append(prec)
            all_predictions.extend(y_pred)
            all_probas.extend(y_pred_proba)
            all_targets.extend(y_test.values)
            
            print(f"Fold {fold+1}: Accuracy={acc:.4f}, Precision={prec:.4f}")
        
        # Entraîner le modèle final sur toutes les données
        print("\nEntraînement du modèle final sur toutes les données...")
        if self.model is None:
            self._create_model()
        self.model.fit(X, y)
        self.feature_names = list(X.columns)
        
        # Métriques agrégées
        overall_accuracy = accuracy_score(all_targets, all_predictions)
        overall_precision = precision_score(all_targets, all_predictions, zero_division=0)
        
        metrics = {
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'mean_precision': np.mean(precisions),
            'std_precision': np.std(precisions),
            'overall_accuracy': overall_accuracy,
            'overall_precision': overall_precision,
            'all_predictions': all_predictions,
            'all_probas': all_probas,
            'all_targets': all_targets
        }
        
        print(f"\n=== Résultats Walk-Forward ===")
        print(f"Accuracy moyenne: {metrics['mean_accuracy']:.4f} ± {metrics['std_accuracy']:.4f}")
        print(f"Precision moyenne: {metrics['mean_precision']:.4f} ± {metrics['std_precision']:.4f}")
        print(f"Accuracy globale: {metrics['overall_accuracy']:.4f}")
        print(f"Precision globale: {metrics['overall_precision']:.4f}")
        
        return metrics
    
    def _create_model_instance(self):
        """Crée une nouvelle instance du modèle."""
        if self.model_type == 'xgboost':
            return xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
                eval_metric='logloss'
            )
        else:
            return LogisticRegression(
                max_iter=1000,
                random_state=42,
                solver='lbfgs'
            )
    
    def save_model(self, filepath: str):
        """
        Sauvegarde le modèle et les métadonnées.
        
        Args:
            filepath: Chemin où sauvegarder le modèle
        """
        if self.model is None:
            raise ValueError("Aucun modèle entraîné à sauvegarder.")
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'window_size': self.window_size,
            'feature_names': self.feature_names
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Modèle sauvegardé dans {filepath}")
    
    @staticmethod
    def load_model(filepath: str) -> dict:
        """
        Charge un modèle sauvegardé.
        
        Args:
            filepath: Chemin vers le modèle
            
        Returns:
            Dictionnaire avec le modèle et les métadonnées
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        return model_data


def main():
    """Fonction principale pour entraîner le modèle."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Entraîner le modèle de prédiction crypto')
    parser.add_argument('--data', type=str, help='Chemin vers le fichier CSV (optionnel)')
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Symbole crypto (pour API)')
    parser.add_argument('--model', type=str, default='xgboost', choices=['xgboost', 'logistic'], help='Type de modèle')
    parser.add_argument('--window', type=int, default=30, help='Taille de la fenêtre glissante')
    parser.add_argument('--output', type=str, default='models/crypto_model.pkl', help='Chemin de sortie du modèle')
    parser.add_argument('--walk-forward', action='store_true', help='Utiliser walk-forward validation')
    
    args = parser.parse_args()
    
    # Charger les données
    loader = DataLoader()
    if args.data:
        print(f"Chargement depuis CSV: {args.data}")
        df = loader.load_from_csv(args.data)
    else:
        print(f"Chargement depuis API pour {args.symbol}...")
        df = loader.load_from_api(symbol=args.symbol, limit=2000)
    
    print(f"Données chargées: {len(df)} bougies")
    
    # Préparer les données
    df_valid, target = loader.prepare_data(window_size=args.window, target_window=5)
    print(f"Données valides après préparation: {len(df_valid)} échantillons")
    
    # Feature engineering
    feature_engineer = FeatureEngineer(window_size=args.window)
    features = feature_engineer.create_features(df_valid)
    
    print(f"Features créées: {features.shape[1]} features")
    print(f"Features: {list(features.columns)}")
    
    # Aligner les indices
    common_idx = features.index.intersection(target.index)
    features = features.loc[common_idx]
    target = target.loc[common_idx]
    
    # Entraîner le modèle
    trainer = ModelTrainer(model_type=args.model, window_size=args.window)
    
    if args.walk_forward:
        metrics = trainer.walk_forward_validation(features, target)
    else:
        metrics = trainer.train(features, target)
    
    # Sauvegarder le modèle
    trainer.save_model(args.output)
    
    print("\n=== Entraînement terminé ===")


if __name__ == '__main__':
    main()
