import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from betabank.config import DROP_COLS, TARGET
from betabank.data import clean, load_data
from betabank.evaluation import (business_summary, compare, evaluate,
                                 find_best_threshold)
from betabank.features import build_preprocessor, split
from betabank.models import get_models
from betabank.sampling import downsample, upsample


@pytest.fixture(scope='module')
def df():
    return clean(load_data())


@pytest.fixture(scope='module')
def prepared(df):
    return split(df)


@pytest.fixture
def toy():
    features = pd.DataFrame({'x': range(10)})
    target = pd.Series([0] * 8 + [1] * 2)
    return features, target


class FixedProbaModel:
    """Modelo falso que devuelve probabilidades conocidas."""

    def __init__(self, proba):
        self.proba = np.asarray(proba)

    def predict_proba(self, features):
        return np.column_stack([1 - self.proba, self.proba])


def test_clean_drops_ids_and_keeps_rows():
    raw = load_data()
    df = clean(raw)
    assert not set(DROP_COLS) & set(df.columns)
    assert len(df) == len(raw)


def test_splits_are_disjoint_and_keep_class_ratio(prepared):
    features_train, features_valid, features_test, target_train, _, target_test = prepared
    assert not set(features_train.index) & set(features_valid.index)
    assert not set(features_train.index) & set(features_test.index)
    assert abs(target_train.mean() - target_test.mean()) < 0.01
    assert TARGET not in features_train.columns


def test_preprocessor_imputes_missing_tenure(prepared):
    features_train = prepared[0]
    assert features_train['Tenure'].isna().any()

    transformed = build_preprocessor().fit_transform(features_train)
    assert not np.isnan(transformed).any()


def test_upsample(toy):
    features, target = upsample(*toy, repeat=4)
    assert len(features) == len(target) == 8 + 2 * 4
    assert (target == 1).sum() == 8


def test_downsample(toy):
    features, target = downsample(*toy, fraction=0.5)
    assert len(features) == len(target) == 4 + 2
    assert (target == 1).sum() == 2


def test_evaluate_returns_metrics(toy):
    features, target = toy
    model = DecisionTreeClassifier(random_state=0).fit(features, target)
    metrics = evaluate(model, features, target)
    assert {'f1', 'auc_roc', 'recall', 'precision'} <= metrics.keys()
    assert all(0 <= value <= 1 for value in metrics.values())


def test_find_best_threshold():
    model = FixedProbaModel([0.1, 0.2, 0.3, 0.35, 0.4, 0.45])
    target = pd.Series([0, 0, 0, 1, 1, 1])
    threshold, f1 = find_best_threshold(model, None, target)
    # cualquier umbral entre 0.30 y 0.35 separa perfectamente las clases
    assert 0.30 < threshold <= 0.35
    assert f1 == 1.0


def test_business_summary_counts():
    model = FixedProbaModel([0.9, 0.2, 0.8, 0.7])
    target = pd.Series([1, 1, 0, 0])
    summary = business_summary(model, None, target, threshold=0.5)
    assert summary == {'clientes_que_se_van': 2, 'detectados': 1,
                       'no_detectados': 1, 'falsas_alarmas': 2}


def test_compare_one_row_per_model_and_strategy(prepared):
    features_train, features_valid, _, target_train, target_valid, _ = prepared
    features_small, target_small = features_train.head(500), target_train.head(500)
    strategies = {
        'ninguna': (features_small, target_small, {}),
        'class_weight': (features_small, target_small,
                         {'classifier__class_weight': 'balanced'}),
    }
    results, fitted = compare(get_models(), strategies, features_valid, target_valid)
    assert len(results) == len(get_models()) * len(strategies)
    assert fitted[('arbol', 'class_weight')].named_steps['classifier'].class_weight == 'balanced'
    assert fitted[('arbol', 'ninguna')].named_steps['classifier'].class_weight is None
