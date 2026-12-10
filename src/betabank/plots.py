import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

from betabank.evaluation import predict_with_threshold

BLUE = '#257de0'
GRAY = '#999999'
TEXT = '#191919'


def plot_class_balance(target, path=None):
    shares = target.value_counts(normalize=True).sort_index()

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(['Se queda (0)', 'Se va (1)'], shares.values, color=BLUE, width=0.5)
    for i, value in enumerate(shares.values):
        ax.text(i, value + 0.02, f'{value:.1%}', ha='center', color=TEXT)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Proporcion de clientes')
    ax.set_title('Proporcion de clientes por clase (Exited)')
    _style(ax)
    _finish(fig, path)


def plot_roc(model, features, target, path=None):
    proba = model.predict_proba(features)[:, 1]
    fpr, tpr, _ = roc_curve(target, proba)
    auc = roc_auc_score(target, proba)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, color=BLUE, linewidth=2, label=f'Modelo (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], color=GRAY, linestyle='--', linewidth=1,
            label='Azar (AUC = 0.5)')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Tasa de falsos positivos')
    ax.set_ylabel('Tasa de verdaderos positivos')
    ax.set_title('Curva ROC en el conjunto de prueba')
    ax.legend(loc='lower right', frameon=False)
    _style(ax)
    _finish(fig, path)


def plot_confusion_matrix(model, features, target, threshold=0.5, path=None):
    pred = predict_with_threshold(model, features, threshold)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        target, pred, display_labels=['Se queda', 'Se va'],
        cmap='Blues', colorbar=False, ax=ax)
    ax.set_xlabel('Prediccion')
    ax.set_ylabel('Real')
    ax.set_title(f'Matriz de confusion en prueba (umbral = {threshold:.2f})')
    _finish(fig, path)


def plot_feature_importance(model, path=None):
    """Importancia de variables de un pipeline con un modelo de arboles."""
    names = model.named_steps['preprocessor'].get_feature_names_out()
    importances = model.named_steps['classifier'].feature_importances_
    importances = pd.Series(importances, index=names).sort_values()

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(importances.index, importances.values, color=BLUE, height=0.6)
    ax.set_xlabel('Importancia (reduccion media de impureza)')
    ax.set_title('Importancia de variables del bosque aleatorio')
    _style(ax, grid_axis='x')
    _finish(fig, path)


def _style(ax, grid_axis='y'):
    """Ejes y cuadricula discretos para que destaquen los datos."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color='#e5e5e5', linewidth=0.8)
    ax.set_axisbelow(True)


def _finish(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches='tight')
    if plt.get_backend().lower() == 'agg':
        plt.close(fig)
    else:
        plt.show()
