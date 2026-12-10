import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def predict_with_threshold(model, features, threshold=0.5):
    """Clase 1 si la probabilidad de abandono es >= threshold."""
    proba = model.predict_proba(features)[:, 1]
    return (proba >= threshold).astype(int)


def evaluate(model, features, target, threshold=0.5):
    """F1, AUC-ROC, recall, precision y exactitud de un modelo ya entrenado."""
    proba = model.predict_proba(features)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        'f1': f1_score(target, pred),
        'auc_roc': roc_auc_score(target, proba),
        'recall': recall_score(target, pred),
        'precision': precision_score(target, pred),
        'accuracy': accuracy_score(target, pred),
    }


def find_best_threshold(model, features, target):
    """Umbral de probabilidad que maximiza F1.

    Usar con el conjunto de validacion, nunca con test.
    Devuelve (umbral, f1 con ese umbral).
    """
    proba = model.predict_proba(features)[:, 1]
    thresholds = np.round(np.arange(0.10, 0.91, 0.01), 2)
    scores = [f1_score(target, (proba >= t).astype(int)) for t in thresholds]
    best = int(np.argmax(scores))
    return float(thresholds[best]), scores[best]


def business_summary(model, features, target, threshold=0.5):
    """Traduce la matriz de confusion a numero de clientes."""
    pred = predict_with_threshold(model, features, threshold)
    _, fp, fn, tp = confusion_matrix(target, pred).ravel()
    return {
        'clientes_que_se_van': int(tp + fn),
        'detectados': int(tp),
        'no_detectados': int(fn),
        'falsas_alarmas': int(fp),
    }


def compare(models, strategies, features_valid, target_valid):
    """Entrena cada modelo con cada estrategia de desequilibrio y lo evalua en validacion.

    models: dict nombre -> pipeline sin entrenar
    strategies: dict nombre -> (features, target, parametros extra del modelo)
        p. ej. {'class_weight': (X, y, {'classifier__class_weight': 'balanced'})}

    Devuelve la tabla de resultados ordenada por F1 y un dict
    (modelo, estrategia) -> pipeline entrenado.
    """
    rows = []
    fitted = {}
    for strategy_name, (features, target, params) in strategies.items():
        for model_name, model in models.items():
            model = clone(model).set_params(**params).fit(features, target)
            fitted[(model_name, strategy_name)] = model
            rows.append({'modelo': model_name, 'estrategia': strategy_name,
                         **evaluate(model, features_valid, target_valid)})

    results = (pd.DataFrame(rows)
               .sort_values('f1', ascending=False)
               .reset_index(drop=True))
    return results, fitted
