"""Pipeline completo: comparacion de modelos, GridSearchCV, ajuste de umbral y evaluacion en test."""
import matplotlib
matplotlib.use('Agg')

from betabank.config import (DOWNSAMPLE_FRACTION, F1_GOAL, FIGURES_DIR, TARGET,
                             UPSAMPLE_REPEAT)
from betabank.data import clean, load_data
from betabank.evaluation import (business_summary, compare, evaluate,
                                 find_best_threshold)
from betabank.features import split
from betabank.models import get_models, tune_random_forest
from betabank.plots import (plot_class_balance, plot_confusion_matrix,
                            plot_feature_importance, plot_roc)
from betabank.sampling import downsample, upsample


def main():
    df = clean(load_data())
    (features_train, features_valid, features_test,
     target_train, target_valid, target_test) = split(df)

    # 1. Comparacion: cada modelo con UNA estrategia de desequilibrio
    strategies = {
        'ninguna': (features_train, target_train, {}),
        'class_weight': (features_train, target_train,
                         {'classifier__class_weight': 'balanced'}),
        'sobremuestreo': (*upsample(features_train, target_train, UPSAMPLE_REPEAT), {}),
        'submuestreo': (*downsample(features_train, target_train, DOWNSAMPLE_FRACTION), {}),
    }
    results, _ = compare(get_models(), strategies, features_valid, target_valid)
    print('1) Comparacion de modelos en validacion (umbral 0.5):')
    print(results.round(4).to_string())

    # 2. Ajuste de hiperparametros del bosque aleatorio
    grid_search = tune_random_forest(features_train, target_train)
    model = grid_search.best_estimator_
    print('\n2) GridSearchCV (bosque aleatorio, scoring=f1):')
    print(f'   Mejores parametros: {grid_search.best_params_}')
    print(f'   F1 en validacion cruzada: {grid_search.best_score_:.4f}')

    # 3. Ajuste del umbral de decision en validacion
    threshold, valid_f1 = find_best_threshold(model, features_valid, target_valid)
    default_f1 = evaluate(model, features_valid, target_valid)['f1']
    print('\n3) Umbral de decision (validacion):')
    print(f'   F1 con umbral 0.50: {default_f1:.4f}')
    print(f'   F1 con umbral {threshold:.2f}: {valid_f1:.4f}')

    # 4. Evaluacion final, una sola vez, en test
    test_metrics = evaluate(model, features_test, target_test, threshold)
    print('\n4) Metricas en test:')
    for name, value in test_metrics.items():
        print(f'   {name:<10} {value:.4f}')

    summary = business_summary(model, features_test, target_test, threshold)
    print(f"\n   De {summary['clientes_que_se_van']} clientes que se van, el modelo "
          f"detecta {summary['detectados']} y deja escapar {summary['no_detectados']}, "
          f"con {summary['falsas_alarmas']} falsas alarmas.")

    if test_metrics['f1'] < F1_GOAL:
        print(f'\nATENCION: F1 en test por debajo del objetivo de {F1_GOAL}')

    FIGURES_DIR.mkdir(exist_ok=True)
    plot_class_balance(df[TARGET], path=FIGURES_DIR / 'class_balance.png')
    plot_roc(model, features_test, target_test, path=FIGURES_DIR / 'roc_curve.png')
    plot_confusion_matrix(model, features_test, target_test, threshold,
                          path=FIGURES_DIR / 'confusion_matrix.png')
    plot_feature_importance(model, path=FIGURES_DIR / 'feature_importance.png')


if __name__ == '__main__':
    main()
