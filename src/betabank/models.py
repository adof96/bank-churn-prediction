from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from betabank.config import CV_FOLDS, PARAM_GRID, RANDOM_STATE
from betabank.features import build_preprocessor


def make_pipeline(classifier):
    """Preprocesamiento + clasificador en un solo objeto."""
    return Pipeline(steps=[
        ('preprocessor', build_preprocessor()),
        ('classifier', classifier),
    ])


def get_models():
    """Modelos candidatos, sin entrenar.

    Ninguno lleva class_weight: el desequilibrio se corrige con UNA sola
    estrategia a la vez (pesos, sobremuestreo o submuestreo) en
    evaluation.compare, para no corregirlo dos veces.
    """
    return {
        'arbol': make_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE)),
        'regresion_logistica': make_pipeline(
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        'bosque_aleatorio': make_pipeline(
            RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE,
                                   min_samples_leaf=3)),
    }


def tune_random_forest(features, target):
    """Busca los mejores hiperparametros del bosque aleatorio con GridSearchCV.

    Se optimiza F1 (no accuracy) porque las clases estan desequilibradas.
    El desequilibrio se trata con class_weight y no con sobremuestreo: si
    duplicamos filas antes de la validacion cruzada, las copias caen en
    folds distintos y el score sale inflado.
    """
    pipeline = make_pipeline(
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True,
                         random_state=RANDOM_STATE)
    grid_search = GridSearchCV(pipeline, PARAM_GRID, scoring='f1', cv=cv,
                               n_jobs=-1)
    grid_search.fit(features, target)
    return grid_search
