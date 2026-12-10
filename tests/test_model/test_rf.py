import numpy as np
import pytest
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    EqualsCondition,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from smac import constants
from smac.model.random_forest.random_forest import RandomForest
from smac.utils.configspace import convert_configurations_to_array

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"


def _get_cs(n_dimensions):
    configspace = ConfigurationSpace(seed=0)
    for i in range(n_dimensions):
        configspace.add(UniformFloatHyperparameter("x%d" % i, 0, 1))

    return configspace


def test_predict_wrong_X_dimensions():
    rs = np.random.RandomState(1)

    model = RandomForest(
        configspace=_get_cs(10),
    )
    X = rs.rand(10)
    with pytest.raises(ValueError, match="Expected 2d array.*"):
        model.predict(X)

    X = rs.rand(10, 10, 10)
    with pytest.raises(ValueError, match="Expected 2d array.*"):
        model.predict(X)

    X = rs.rand(10, 5)

    with pytest.raises(ValueError, match="Feature mismatch: .*"):
        model.predict(X)


def test_predict():
    rs = np.random.RandomState(1)
    X = rs.rand(20, 10)
    Y = rs.rand(10, 1)
    model = RandomForest(configspace=_get_cs(10))
    model.train(X[:10], Y[:10])
    m_hat, v_hat = model.predict(X[10:])
    assert m_hat.shape == (10, 1)
    assert v_hat.shape == (10, 1)


def test_train_with_pca():
    rs = np.random.RandomState(1)
    X = rs.rand(20, 20)
    Y = rs.rand(20, 1)

    F = {}
    for i in range(10):
        F[f"instance-{i}"] = list(rs.rand(10))

    model = RandomForest(
        configspace=_get_cs(10),
        pca_components=2,
        instance_features=F,
    )
    model.train(X, Y)

    assert model._n_features == 10
    assert model._n_hps == 10
    assert model.transformer.pca_ is not None
    assert model.transformer.scaler_ is not None


def test_predict_marginalized_over_instances_wrong_X_dimensions():
    rs = np.random.RandomState(1)
    F = {}
    for i in range(10):
        F[f"instance-{i}"] = list(rs.rand(2))

    model = RandomForest(
        configspace=_get_cs(10),
        instance_features=F,
    )
    X = rs.rand(10)
    with pytest.raises(ValueError, match="Expected 2d array.*"):
        model.predict_marginalized(X)

    X = rs.rand(10, 10, 10)
    with pytest.raises(ValueError, match="Expected 2d array.*"):
        model.predict_marginalized(X)


def test_predict_marginalized_no_features():
    """The RF should fall back to the regular predict() method."""

    rs = np.random.RandomState(1)
    X = rs.rand(20, 10)
    Y = rs.rand(10, 1)
    model = RandomForest(configspace=_get_cs(10))
    model.train(X[:10], Y[:10])
    model.predict(X[10:])


def test_predict_marginalized():
    rs = np.random.RandomState(1)
    X = rs.rand(20, 10)
    F = {}
    for i in range(10):
        F[f"instance-{i}"] = list(rs.rand(5))
    Y = rs.rand(len(X) * len(F), 1)
    X_ = rs.rand(200, 15)

    model = RandomForest(
        configspace=_get_cs(10),
        instance_features=F,
    )
    model.train(X_, Y)
    means, variances = model.predict_marginalized(X)
    assert means.shape == (20, 1)
    assert variances.shape == (20, 1)

    # now we need tp ensure that the prediction results is the same as we do that prediction individually
    n_estimators = model._rf_opts["n_estimators"]
    n_features = len(F)
    n_data = len(X)

    all_features = np.asarray(list(F.values()))
    all_preds = np.empty(
        [n_data, n_estimators, n_features]
    )
    for i_tree in range(n_estimators):
        for i_feat in range(n_features):
            for i_data in range(n_data):
                x_input = np.concatenate([X[i_data], all_features[i_feat]])[None, :]
                all_preds[[i_data], i_tree, i_feat] = model._rf.estimators_[i_tree].predict(x_input)
    pred_marginalized_over_instance = np.mean(all_preds, -1)
    assert np.allclose(np.mean(pred_marginalized_over_instance, axis=-1, keepdims=True), means)
    assert np.allclose(np.var(pred_marginalized_over_instance, axis=-1, keepdims=True), variances)


def test_predict_marginalized_batch_matches_single_configs():
    """Predicting a batch of configurations must give the same result as predicting them one at a time."""
    rs = np.random.RandomState(1)
    F = {f"instance-{i}": list(rs.rand(3)) for i in range(7)}
    model = RandomForest(configspace=_get_cs(4), instance_features=F)
    model.train(rs.rand(100, 7), rs.rand(100, 1))

    X = rs.rand(5, 4)
    means, variances = model.predict_marginalized(X)
    for i in range(len(X)):
        mean, variance = model.predict_marginalized(X[[i]])
        assert np.allclose(mean, means[i])
        assert np.allclose(variance, variances[i])


@pytest.mark.parametrize("log_y", [False, True])
def test_predict_marginalized_log_y(log_y):
    """With log_y, the per-instance predictions of each tree have to be averaged in the original space."""
    rs = np.random.RandomState(1)
    F = {f"instance-{i}": [i] for i in range(10)}
    X_train = np.hstack([rs.rand(200, 2), rs.randint(0, 10, (200, 1))])
    # log-transformed costs; the instances differ strongly in their costs
    Y = 8 * X_train[:, [0]] + X_train[:, [2]] / 2 + np.log1p(rs.rand(200, 1))
    model = RandomForest(configspace=_get_cs(2), instance_features=F, log_y=log_y, seed=1)
    model.train(X_train, Y)

    X = rs.rand(20, 2)
    means, variances = model.predict_marginalized(X)

    F_all = np.asarray(list(F.values()))
    per_tree = []
    for tree in model._rf.estimators_:
        preds = np.array([tree.predict(np.hstack([X, np.tile(f, (len(X), 1))]).astype(np.float32)) for f in F_all])
        per_tree.append(np.log(np.mean(np.exp(preds), axis=0)) if log_y else np.mean(preds, axis=0))
    per_tree = np.array(per_tree).T
    assert np.allclose(per_tree.mean(axis=1, keepdims=True), means)
    assert np.allclose(np.maximum(per_tree.var(axis=1, keepdims=True), model._var_threshold), variances)


def test_predict_marginalized_mocked():
    rs = np.random.RandomState(1)
    F = {}
    for i in range(10):
        F[f"instance-{i}"] = list(rs.rand(5))

    model = RandomForest(
        configspace=_get_cs(10),
        instance_features=F,
    )
    X = rs.rand(20, 10)
    Y = rs.randint(1, size=(len(X) * len(F), 1)) * 1.0
    X_ = rs.rand(200, 15)
    model.train(X_, Y)
    means, variances = model.predict_marginalized(rs.rand(11, 10))
    assert means.shape == (11, 1)
    assert variances.shape == (11, 1)
    for i in range(11):
        assert means[i] == 0.0
        assert variances[i] == 1.0e-10


def test_predict_with_actual_values():
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    y = np.array([[0.1], [0.2], [9], [9.2], [100.0], [100.2], [109.0], [109.2]], dtype=np.float64)
    model = RandomForest(
        configspace=_get_cs(3),
        instance_features=None,
        seed=12345,
        ratio_features=1.0,
    )
    model.train(np.vstack((X, X, X, X, X, X, X, X)), np.vstack((y, y, y, y, y, y, y, y)))

    y_hat, _ = model.predict(X)
    for y_i, y_hat_i in zip(y.reshape((1, -1)).flatten(), y_hat.reshape((1, -1)).flatten()):
        assert pytest.approx(y_i, 0.1) == y_hat_i


def test_with_ordinal():
    cs = ConfigurationSpace(seed=0)
    cs.add(CategoricalHyperparameter("a", [0, 1], default_value=0))
    cs.add(OrdinalHyperparameter("b", [0, 1], default_value=1))
    cs.add(UniformFloatHyperparameter("c", lower=0.0, upper=1.0, default_value=1))
    cs.add(UniformIntegerHyperparameter("d", lower=0, upper=10, default_value=1))

    F = {}
    for i in range(1):
        F[f"instance-{i}"] = [0, 0, 0]

    model = RandomForest(
        configspace=cs,
        instance_features=F,
        ratio_features=1.0,
        pca_components=9,
    )

    X = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 9.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 4.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    y = np.array([0, 1, 2, 3], dtype=np.float64)

    X_train = np.vstack((X, X, X, X, X, X, X, X, X, X))
    y_train = np.vstack((y, y, y, y, y, y, y, y, y, y))

    model.train(X_train, y_train.reshape((-1, 1)))
    mean, _ = model.predict(X)
    for idx, m in enumerate(mean):
        assert pytest.approx(y[idx], 0.05) == m


def test_rf_on_sklearn_data():
    import sklearn.datasets

    X, y = sklearn.datasets.load_diabetes(return_X_y=True, scaled=False)
    rs = np.random.RandomState(1)

    cv = sklearn.model_selection.KFold(shuffle=True, random_state=rs, n_splits=2)

    for do_log in [False, True]:
        if do_log:
            targets = np.log(y)
            model = RandomForest(
                configspace=_get_cs(X.shape[1]),
                ratio_features=1.0,
                pca_components=100,
                log_y=True,
            )
            maes = [0.3805400070792393, 0.36717604985751057]
        else:
            targets = y
            model = RandomForest(
                configspace=_get_cs(X.shape[1]),
                seed=1,
                ratio_features=1.0,
                pca_components=100,
            )
            maes = [51.68234801146566, 49.35641835288894]

        for i, (train_split, test_split) in enumerate(cv.split(X, targets)):
            X_train = X[train_split]
            y_train = targets[train_split]
            X_test = X[test_split]
            y_test = targets[test_split]
            model.train(X_train, y_train)
            y_hat, mu_hat = model.predict(X_test)
            mae = np.mean(np.abs(y_hat.flatten() - y_test), dtype=float)

            assert pytest.approx(mae, 0.1) == maes[i]


def test_impute_inactive_hyperparameters():
    cs = ConfigurationSpace(seed=0)
    a = CategoricalHyperparameter("a", [0, 1, 2])
    b = CategoricalHyperparameter("b", [0, 1])
    c = UniformFloatHyperparameter("c", 0, 1)
    d = OrdinalHyperparameter("d", [0, 1, 2])
    cs.add([a, b, c, d])
    cs.add([EqualsCondition(b, a, 1), EqualsCondition(c, a, 0), EqualsCondition(d, a, 2)])

    configs = cs.sample_configuration(size=100)
    config_array = convert_configurations_to_array(configs)
    for line in config_array:
        if line[0] == 0:
            assert np.isnan(line[1])
            assert np.isnan(line[3])
        elif line[0] == 1:
            assert np.isnan(line[2])
            assert np.isnan(line[3])
        elif line[0] == 2:
            assert np.isnan(line[1])
            assert np.isnan(line[2])

    model = RandomForest(configspace=cs)
    config_array = model._impute_inactive(config_array)
    for line in config_array:
        if line[0] == 0:
            assert line[1] == 2
            assert line[3] == 3
        elif line[0] == 1:
            assert line[2] == -1
            assert line[3] == 3
        elif line[0] == 2:
            assert line[1] == 2
            assert line[2] == -1


def test_rf_with_log_y():
    X = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    y = np.array([[0.1], [0.2], [9], [9.2], [100.0], [100.2], [109.0], [109.2]], dtype=np.float64)
    model1 = RandomForest(
        configspace=_get_cs(3),
        instance_features=None,
        seed=12345,
        ratio_features=1.0,
        log_y=True
    )
    model1.train(np.vstack((X, X, X, X, X, X, X, X)), np.vstack((y, y, y, y, y, y, y, y)))
    X_test = np.random.rand(10, 3)

    mean1, var1 = model1.predict(X_test)
    #for y_i, y_hat_i in zip(y.reshape((1, -1)).flatten(), y_hat.reshape((1, -1)).flatten()):
    #    assert pytest.approx(y_i, 0.1) == y_hat_i

    # The following should be equivalent to the log_y version

    model2 = RandomForest(
        configspace=_get_cs(3),
        instance_features=None,
        seed=12345,
        ratio_features=1.0,
        log_y=False
    )
    all_preds = []
    third_dimension = 0

    model2.train(np.vstack((X, X, X, X, X, X, X, X)), np.vstack((y, y, y, y, y, y, y, y)))

    # Gather data in a list of 2d arrays and get statistics about the required size of the 3d array
    for row_X in X_test:
        preds_per_tree = [estimator.predict(row_X[None, :]) for estimator in model2._rf.estimators_]
        #preds_per_tree = model_no_logy._rf.all_leaf_values(row_X)
        all_preds.append(preds_per_tree)
        max_num_leaf_data = max(map(len, preds_per_tree))
        third_dimension = max(max_num_leaf_data, third_dimension)

    # Transform list of 2d arrays into a 3d array
    preds_as_array = np.zeros((X_test.shape[0], model2._rf_opts['n_estimators'], third_dimension)) * np.nan
    for i, preds_per_tree in enumerate(all_preds):
        for j, pred in enumerate(preds_per_tree):
            preds_as_array[i, j, : len(pred)] = pred

    # Do all necessary computation with vectorized functions
    preds_as_array = np.log(np.nanmean(np.exp(preds_as_array), axis=2) + constants.VERY_SMALL_NUMBER)

    # Compute the mean and the variance across the different trees
    mean2 = preds_as_array.mean(axis=1, keepdims=True)
    var2 = preds_as_array.var(axis=1, keepdims=True)

    assert np.allclose(mean1, mean2)
    assert np.allclose(var1, var2)

