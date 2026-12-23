import numpy as np
import pytest

from smac import BlackBoxFacade
from smac.model.surrogate_transformer import SurrogateTransformer
from smac.runhistory.encoder import RunHistoryEIPSEncoder, RunHistoryLogEncoder


@pytest.fixture
def log_encoder(configspace_small, make_scenario):
    return RunHistoryLogEncoder(make_scenario(configspace_small))


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
def test_normalization_uses_transformed_targets(log_encoder, scale):
    rng = np.random.RandomState(0)
    X = rng.rand(20, 3)
    y = scale * 10 ** rng.uniform(0, 3, size=(20, 1))
    y_before = y.copy()

    transformer = SurrogateTransformer(
        n_hps=3,
        n_features=0,
        instance_features=None,
        y_transform=log_encoder.transform_response_values,
        normalize_y=True,
    )
    _, y_transformed = transformer.fit_transform(X, y)

    np.testing.assert_allclose(y_transformed.mean(), 0, atol=1e-10)
    np.testing.assert_allclose(y_transformed.std(), 1)
    np.testing.assert_allclose(transformer.untransform_y(y_transformed), np.log(y))
    np.testing.assert_array_equal(y, y_before)


def test_training_does_not_modify_targets(configspace_small, make_scenario):
    encoder = RunHistoryEIPSEncoder(make_scenario(configspace_small))
    X = np.random.RandomState(0).rand(5, 3)
    y = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0], [5.0, 6.0]])
    y_before = y.copy()

    transformer = SurrogateTransformer(
        n_hps=3,
        n_features=0,
        instance_features=None,
        y_transform=encoder.transform_response_values,
        normalize_y=False,
    )
    for _ in range(2):
        _, y_transformed = transformer.fit_transform(X, y)
        np.testing.assert_allclose(y_transformed[:, 1], np.log(1 + y_before[:, 1]))
    np.testing.assert_array_equal(y, y_before)


def test_gp_predictions_scale_with_costs(log_encoder, configspace_small, make_scenario):
    """Multiplying all costs by a constant only shifts the predictions of the log costs."""
    X = np.array([c.get_array() for c in configspace_small.sample_configuration(20)])
    y = np.exp(X.sum(axis=1, keepdims=True))

    predictions = []
    for scale in (1.0, 1e4):
        model = BlackBoxFacade.get_model(make_scenario(configspace_small))
        model.set_y_transform(log_encoder.transform_response_values)
        model.train(X, scale * y)
        mean, var = model.predict_marginalized(X)
        predictions.append((mean - np.log(scale), var))

    np.testing.assert_allclose(predictions[0][0], predictions[1][0], atol=1e-4)
    np.testing.assert_allclose(predictions[0][1], predictions[1][1], atol=1e-4)
    np.testing.assert_allclose(predictions[0][0], np.log(y), atol=0.1)
