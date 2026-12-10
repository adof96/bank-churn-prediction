import pandas as pd

from betabank.config import DATA_PATH, DROP_COLS


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    """Elimina las columnas identificadoras.

    Los valores ausentes de Tenure no se borran: los imputa el pipeline
    (ver features.build_preprocessor) con la mediana de entrenamiento.
    """
    return df.drop(columns=DROP_COLS)
