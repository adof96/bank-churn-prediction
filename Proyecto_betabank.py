# %% [markdown]
# # Introduccion
# Los clientes de Beta Bank se están yendo, cada mes, poco a poco. Los banqueros descubrieron que es más barato salvar a los clientes existentes que atraer nuevos.
#
# Necesitamos predecir si un cliente dejará el banco pronto. Tenemos los datos sobre el comportamiento pasado de los clientes y la terminación de contratos con el banco.
#
# Crearemos un modelo con el máximo valor F1 posible. Necesitamos un valor F1 de al menos 0.59. Verificaremos F1 para el conjunto de prueba.
#
# Además, debemos medir la métrica AUC-ROC y compararla con el valor F1
#
# La logica del proyecto vive en el paquete `src/betabank`; este notebook la usa para contar el analisis paso a paso.

# %% [markdown]
# ## Inicializacion y carga de datos

# %%
from betabank.config import DOWNSAMPLE_FRACTION, F1_GOAL, TARGET, UPSAMPLE_REPEAT
from betabank.data import clean, load_data
from betabank.evaluation import (business_summary, compare, evaluate,
                                 find_best_threshold)
from betabank.features import split
from betabank.models import get_models, tune_random_forest
from betabank.plots import (plot_class_balance, plot_confusion_matrix,
                            plot_feature_importance, plot_roc)
from betabank.sampling import downsample, upsample

# %%
df = load_data()
df.info()
df.head()


# %% [markdown]
# ## Limpieza de datos
# `RowNumber`, `CustomerId` y `Surname` son identificadores: no dicen nada sobre si el cliente se ira y `Surname` generaria miles de columnas al codificarla, asi que las eliminamos.
#
# La columna `Tenure` tiene alrededor de un 9% de valores ausentes. En lugar de borrar esas filas (perderiamos 909 clientes), las imputamos con la mediana dentro del pipeline del modelo.

# %%
print(100 * df.isna().sum() / df.shape[0])

# %%
df = clean(df)
df.shape


# %% [markdown]
# ### Division de los datos
# Dividimos en entrenamiento (60%), validacion (20%) y prueba (20%), estratificando por la clase objetivo.
#
# La imputacion, el escalado y el one-hot encoding van dentro de un `Pipeline` (ver `features.build_preprocessor`), asi que se ajustan solo con los datos de entrenamiento y no hay fuga de informacion hacia validacion y prueba.

# %%
(features_train, features_valid, features_test,
 target_train, target_valid, target_test) = split(df)

print(features_train.shape, features_valid.shape, features_test.shape)


# %% [markdown]
# ## Examinar el equilibrio de clases

# %%
plot_class_balance(df[TARGET])
print(df[TARGET].value_counts(normalize=True))

# %% [markdown]
# Alrededor del 20% de los clientes han abandonado el banco: las clases estan desequilibradas.

# %% [markdown]
# ### Prueba de consistencia
# Entrenamos un arbol de decision sin tener en cuenta el desequilibrio y lo comparamos con un modelo constante que siempre predice 0.

# %%
models = get_models()
tree = models['arbol'].fit(features_train, target_train)
tree_metrics = evaluate(tree, features_valid, target_valid)

print('Exactitud del arbol:          ', tree_metrics['accuracy'])
print('Exactitud del modelo constante:', (target_valid == 0).mean())

# %% [markdown]
# La exactitud del arbol es incluso menor que la del modelo constante, que siempre elige la clase mas frecuente. La exactitud no es una buena metrica cuando hay desequilibrio de clases.

# %% [markdown]
# ### Evaluacion del modelo

# %%
plot_confusion_matrix(tree, features_valid, target_valid)
print('Recall:   ', tree_metrics['recall'])
print('Precision:', tree_metrics['precision'])
print('F1:       ', tree_metrics['f1'])

# %% [markdown]
# El modelo deja escapar a muchos clientes que si se van. Necesitamos un F1 de al menos 0.59, por lo que hay que corregir el desequilibrio.


# %% [markdown]
# ## Mejora de la calidad del modelo
# ### 1. Estrategias para el desequilibrio
# Probamos cada modelo (arbol, regresion logistica y bosque aleatorio) con cuatro estrategias: ninguna, pesos de clase (`class_weight='balanced'`), sobremuestreo y submuestreo.
#
# Importante: usamos **una sola estrategia a la vez**. Si combinamos `class_weight='balanced'` con sobremuestreo, el peso se recalcula sobre los datos ya equilibrados y la correccion se anula (o se duplica, segun el modelo).

# %%
strategies = {
    'ninguna': (features_train, target_train, {}),
    'class_weight': (features_train, target_train,
                     {'classifier__class_weight': 'balanced'}),
    'sobremuestreo': (*upsample(features_train, target_train, UPSAMPLE_REPEAT), {}),
    'submuestreo': (*downsample(features_train, target_train, DOWNSAMPLE_FRACTION), {}),
}
results, fitted = compare(models, strategies, features_valid, target_valid)
results.round(4)

# %% [markdown]
# El bosque aleatorio supera claramente a los demas modelos. Con cualquier estrategia de desequilibrio su F1 sube respecto a no hacer nada (0.57), y la mejor es `class_weight` (F1 ≈ 0.64 en validacion). El submuestreo aumenta mucho el recall, pero baja tanto la precision que el F1 empeora. La regresion logistica y los arboles se quedan alrededor de 0.5.

# %% [markdown]
# ### 2. Ajuste de hiperparametros con GridSearchCV
# Buscamos los mejores hiperparametros del bosque aleatorio con validacion cruzada estratificada de 5 folds, optimizando **F1** (no accuracy).
#
# El desequilibrio se trata con `class_weight` y no con sobremuestreo: si duplicamos filas antes de la validacion cruzada, las copias caen en folds distintos y el score sale inflado.

# %%
grid_search = tune_random_forest(features_train, target_train)
model = grid_search.best_estimator_

print('Mejores parametros:', grid_search.best_params_)
print('F1 en validacion cruzada:', round(grid_search.best_score_, 4))

# %% [markdown]
# ### 3. Ajuste del umbral de decision
# `predict()` clasifica como "se va" a quien tenga probabilidad >= 0.5. Ese umbral no tiene por que ser el mejor para F1, asi que buscamos el umbral que maximiza F1 en **validacion** (nunca en prueba).

# %%
threshold, valid_f1 = find_best_threshold(model, features_valid, target_valid)

print('F1 en validacion con umbral 0.50:', round(evaluate(model, features_valid, target_valid)['f1'], 4))
print(f'F1 en validacion con umbral {threshold:.2f}:', round(valid_f1, 4))


# %% [markdown]
# ## Prueba final del mejor modelo
# Evaluamos una sola vez en el conjunto de prueba con el umbral elegido en validacion.

# %%
test_metrics = evaluate(model, features_test, target_test, threshold)

for name, value in test_metrics.items():
    print(f'{name:<10} {value:.4f}')
print('Objetivo alcanzado:', test_metrics['f1'] >= F1_GOAL)

# %%
plot_confusion_matrix(model, features_test, target_test, threshold)
business_summary(model, features_test, target_test, threshold)

# %% [markdown]
# ## Curva ROC

# %%
plot_roc(model, features_test, target_test)

# %% [markdown]
# ## Importancia de variables

# %%
plot_feature_importance(model)

# %% [markdown]
# ## Conclusiones
# En el conjunto de prueba el bosque aleatorio ajustado obtiene F1 ≈ 0.62, por encima del objetivo de 0.59, y AUC-ROC ≈ 0.87.
#
# En terminos de negocio: de 407 clientes que se van en el conjunto de prueba, el modelo detecta 236, deja escapar 171 y genera 121 falsas alarmas. Si la campaña de retencion es barata, conviene bajar el umbral para detectar mas clientes a cambio de mas falsas alarmas.
#
# El F1 en prueba (0.62) es algo menor que en validacion (0.64): el umbral se eligio en un conjunto de 2,000 clientes y parte de esa mejora es ruido. Por eso se elige en validacion y se reporta en prueba.
#
# El AUC-ROC es bastante mayor que el F1 porque mide la capacidad del modelo para ordenar a los clientes por riesgo con todos los umbrales posibles; el F1 solo evalua un umbral.
#
# Las variables mas importantes son la edad (`Age`) y el numero de productos (`NumOfProducts`), seguidas del saldo (`Balance`) y de si el cliente es activo (`IsActiveMember`).
