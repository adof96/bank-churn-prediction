from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from betabank.config import (CATEGORICAL, NUMERIC, RANDOM_STATE, TARGET,
                             TEST_SIZE, VALID_SIZE)


def split(df):
    """Divide en train / valid / test estratificando por la clase objetivo."""
    target = df[TARGET]
    features = df.drop(TARGET, axis=1)

    features_rest, features_test, target_rest, target_test = train_test_split(
        features, target, test_size=TEST_SIZE,
        stratify=target, random_state=RANDOM_STATE
    )
    features_train, features_valid, target_train, target_valid = train_test_split(
        features_rest, target_rest, test_size=VALID_SIZE / (1 - TEST_SIZE),
        stratify=target_rest, random_state=RANDOM_STATE
    )
    return (features_train, features_valid, features_test,
            target_train, target_valid, target_test)


def build_preprocessor():
    """Imputacion, escalado y one-hot encoding.

    Va dentro del Pipeline del modelo, asi que todo se ajusta solo con los
    datos de entrenamiento (sin fuga de informacion hacia valid / test).
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first')),
    ])
    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC),
            ('cat', categorical_transformer, CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
