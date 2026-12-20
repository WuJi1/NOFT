from types import SimpleNamespace

from config.methods.oftnull import (
    METHOD_CONFIG,
    TRAIN_GRADIENT_ACCUMULATION_STEPS,
)
from method.custom.oftnull.integration import OftnullIntegration


def _integration_for_task(task_id: int) -> OftnullIntegration:
    config = dict(METHOD_CONFIG)
    config.update(benchmark="ucit", cur_task=task_id)
    return OftnullIntegration(SimpleNamespace(**config))


def test_reference_ucit_covariance_batch_sizes():
    train_batches = [6] * 6
    expected_covariance_batches = [12] * 6

    actual = [
        _integration_for_task(task_id)._post_train_covariance_batch_size(train_batch)
        for task_id, train_batch in enumerate(train_batches)
    ]

    assert actual == expected_covariance_batches


def test_ucit_task2_and_task3_covariance_oom_retries_halve_batch():
    for task_id in (2, 3):
        integration = _integration_for_task(task_id)
        assert integration._post_train_covariance_batch_candidates(6) == [12, 6, 3, 1]


def test_reference_ucit_gradient_accumulation_is_explicitly_one():
    assert TRAIN_GRADIENT_ACCUMULATION_STEPS == 1


def test_reference_trigap_covariance_batch_sizes_are_explicit():
    train_batches = [8] * 10
    expected_covariance_batches = [16] * 10
    actual = []
    for task_id, train_batch in enumerate(train_batches):
        config = dict(METHOD_CONFIG)
        config.update(benchmark="trigap", cur_task=task_id)
        integration = OftnullIntegration(SimpleNamespace(**config))
        actual.append(integration._post_train_covariance_batch_size(train_batch))

    assert actual == expected_covariance_batches


def test_trigap_covariance_oom_retries_halve_reference_batch():
    for task_id in range(10):
        config = dict(METHOD_CONFIG)
        config.update(benchmark="trigap", cur_task=task_id)
        integration = OftnullIntegration(SimpleNamespace(**config))
        assert integration._post_train_covariance_batch_candidates(8) == [16, 8, 4, 2, 1]


def test_covariance_oom_candidates_start_above_training_batch():
    integration = _integration_for_task(0)

    assert integration._post_train_covariance_batch_candidates(6) == [12, 6, 3, 1]


def test_explicit_covariance_batch_is_not_capped_by_training_batch():
    integration = OftnullIntegration(
        SimpleNamespace(
            benchmark="ucit",
            cur_task=0,
            post_train_covariance_batch_size=16,
            post_train_covariance_batch_size_by_task={},
            post_train_covariance_batch_multiplier=1,
            post_train_covariance_batch_multiplier_by_task={},
        )
    )

    assert integration._post_train_covariance_batch_size(8) == 16


def test_covariance_dataloader_temporarily_scales_batch_and_restores_trainer():
    integration = _integration_for_task(0)

    class FakeTrainer:
        def __init__(self):
            self.args = SimpleNamespace(per_device_train_batch_size=6)
            self._train_batch_size = 24
            self.seen = None

        def get_train_dataloader(self):
            self.seen = (
                self.args.per_device_train_batch_size,
                self._train_batch_size,
            )
            return "loader"

    trainer = FakeTrainer()
    loader, train_batch, covariance_batch = integration._get_post_train_covariance_dataloader(
        trainer
    )

    assert loader == "loader"
    assert (train_batch, covariance_batch) == (6, 12)
    assert trainer.seen == (12, 48)
    assert trainer.args.per_device_train_batch_size == 6
    assert trainer._train_batch_size == 24
