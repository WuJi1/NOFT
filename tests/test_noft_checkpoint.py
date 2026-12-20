import os
import tempfile
from types import SimpleNamespace

import torch
from transformers import PretrainedConfig, PreTrainedModel

from PEFT import OFTNullConfig, get_peft_model
from PEFT.tuners.custom.oftnull import Linear
from core.load_model import _resolve_oftnull_merged_model_path
from core.save_checkpoint import _save_oftnull_merged_model
from method.custom.oftnull.integration import OftnullIntegration


class _TinyConfig(PretrainedConfig):
    model_type = "oftnull-merged-save-test"


class _TinyModel(PreTrainedModel):
    config_class = _TinyConfig

    def __init__(self, config):
        super().__init__(config)
        self.proj = torch.nn.Linear(8, 5, bias=False)
        self.post_init()

    def forward(self, inputs):
        return self.proj(inputs)


class _TinyQwenConfig(_TinyConfig):
    model_type = "qwen3_vl"


class _TinyQwenModel(_TinyModel):
    config_class = _TinyQwenConfig


class _FakeQwenProcessor:
    def save_pretrained(self, output_dir):
        for filename in ("preprocessor_config.json", "video_preprocessor_config.json"):
            with open(os.path.join(output_dir, filename), "w", encoding="utf-8") as handle:
                handle.write("{}\n")


def test_conjugated_permutation_preserves_identity_and_null_complement():
    torch.manual_seed(17)
    basis, _ = torch.linalg.qr(torch.randn(8, 8))
    null_space = basis[:, :4]
    protected = basis[:, 4:]
    layer = Linear(
        torch.nn.Linear(8, 5, bias=False),
        "default",
        r=2,
        null_space=null_space,
        poet_random_permutation=True,
    )

    assert torch.allclose(layer.get_delta_weight("default"), torch.eye(8), atol=1e-6)
    layer.oft_null_r["default"].data.normal_()
    rotation = layer.get_delta_weight("default")
    assert torch.allclose(rotation.T @ rotation, torch.eye(8), atol=2e-5, rtol=2e-5)
    assert torch.allclose(rotation @ protected, protected, atol=2e-5, rtol=2e-5)

    inputs = torch.randn(7, 8)
    actual = layer._apply_adapter_rotation_to_features(inputs, "default")
    assert torch.allclose(actual, inputs @ rotation, atol=2e-5, rtol=2e-5)


def test_merge_reinitialize_is_function_preserving():
    torch.manual_seed(3)
    layer = Linear(
        torch.nn.Linear(8, 5, bias=True),
        "default",
        r=2,
        poet_random_permutation=True,
    )
    inputs = torch.randn(6, 8)
    layer.oft_null_r["default"].data.normal_()
    expected = layer(inputs).detach()
    old_permutation = layer.oft_null_permutation["default"].detach().clone()

    reset_parameters = layer.merge_and_reinitialize(resample_permutation=False)

    assert reset_parameters == [layer.oft_null_r["default"]]
    assert torch.count_nonzero(layer.oft_null_r["default"]) == 0
    assert torch.allclose(layer.get_delta_weight("default"), torch.eye(8), atol=1e-6)
    assert torch.allclose(layer(inputs), expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(old_permutation, layer.oft_null_permutation["default"])


def test_task_end_final_merge_runs_once():
    torch.manual_seed(13)
    layer = Linear(
        torch.nn.Linear(8, 5, bias=False),
        "default",
        r=2,
        poet_random_permutation=True,
    )
    model = torch.nn.Sequential(layer)
    layer.oft_null_r["default"].data.normal_()
    inputs = torch.randn(4, 8)
    expected = model(inputs).detach()

    integration = OftnullIntegration(SimpleNamespace())
    assert integration._final_merge_for_checkpoint(model) == 1
    assert integration._final_merge_complete
    assert torch.count_nonzero(layer.oft_null_r["default"]) == 0
    assert torch.allclose(model(inputs), expected, atol=2e-5, rtol=2e-5)

    weight_after_first_merge = layer.base_layer.weight.detach().clone()
    assert integration._final_merge_for_checkpoint(model) == 0
    assert torch.equal(layer.base_layer.weight, weight_after_first_merge)


def test_finalized_adapter_bypass_preserves_weights_and_restores_state():
    torch.manual_seed(23)
    layer = Linear(
        torch.nn.Linear(8, 5, bias=False),
        "default",
        r=2,
        poet_random_permutation=True,
    )
    model = torch.nn.Sequential(layer)
    layer.oft_null_r["default"].data.normal_()
    inputs = torch.randn(4, 8)

    integration = OftnullIntegration(SimpleNamespace())
    integration._final_merge_for_checkpoint(model)
    expected = model(inputs).detach()
    merged_weight = layer.base_layer.weight.detach().clone()

    try:
        with integration._bypass_finalized_adapters_for_covariance(model) as count:
            assert count == 1
            assert layer.disable_adapters
            assert torch.allclose(model(inputs), expected, atol=2e-5, rtol=2e-5)
            assert torch.equal(layer.base_layer.weight, merged_weight)
            raise RuntimeError("exercise restoration")
    except RuntimeError as error:
        assert str(error) == "exercise restoration"

    assert not layer.disable_adapters
    assert torch.equal(layer.base_layer.weight, merged_weight)
    assert torch.allclose(model(inputs), expected, atol=2e-5, rtol=2e-5)


def test_finalized_null_spaces_can_be_parked_without_changing_merged_model():
    torch.manual_seed(29)
    basis, _ = torch.linalg.qr(torch.randn(8, 8))
    layer = Linear(
        torch.nn.Linear(8, 5, bias=False),
        "default",
        r=2,
        null_space=basis[:, :4],
    )
    model = torch.nn.Sequential(layer)
    layer.oft_null_r["default"].data.normal_()
    inputs = torch.randn(4, 8)
    expected = model(inputs).detach()

    integration = OftnullIntegration(SimpleNamespace())
    integration._final_merge_for_checkpoint(model)
    merged_weight = layer.base_layer.weight.detach().clone()

    parked, parked_bytes = integration._park_finalized_null_spaces(
        model,
        cuda_only=False,
    )
    assert parked_bytes == 8 * 4 * basis.element_size()
    assert layer._buffers["null_space_default"] is None

    with integration._bypass_finalized_adapters_for_covariance(model):
        assert torch.allclose(model(inputs), expected, atol=2e-5, rtol=2e-5)
        assert torch.equal(layer.base_layer.weight, merged_weight)

    integration._restore_parked_null_spaces(parked)
    assert layer._buffers["null_space_default"].device.type == "cpu"
    assert torch.allclose(model(inputs), expected, atol=2e-5, rtol=2e-5)


def test_final_merged_checkpoint_round_trip():
    torch.manual_seed(19)
    model = get_peft_model(
        _TinyModel(_TinyConfig()),
        OFTNullConfig(
            r=2,
            target_modules=["proj"],
        ),
    )
    layer = model.base_model.model.proj
    layer.oft_null_r["default"].data.normal_()
    inputs = torch.randn(3, 8)
    expected = model(inputs).detach()

    integration = OftnullIntegration(
        SimpleNamespace(cur_task=1)
    )
    integration._final_merge_for_checkpoint(model)
    core_model = SimpleNamespace(_integration=integration)

    with tempfile.TemporaryDirectory() as output_dir:
        assert _save_oftnull_merged_model(model, core_model, output_dir)
        merged_dir = os.path.join(output_dir, "merged_model")
        assert os.path.isfile(os.path.join(merged_dir, "config.json"))
        assert os.path.isfile(os.path.join(merged_dir, "oftnull_merged_manifest.json"))
        assert _resolve_oftnull_merged_model_path(output_dir) == merged_dir
        restored = _TinyModel.from_pretrained(merged_dir)

    assert torch.allclose(restored(inputs), expected, atol=2e-5, rtol=2e-5)


def test_qwen_final_merged_checkpoint_saves_processor_metadata():
    model = get_peft_model(
        _TinyQwenModel(_TinyQwenConfig()),
        OFTNullConfig(r=2, target_modules=["proj"]),
    )
    model.base_model.model.processor = _FakeQwenProcessor()
    integration = OftnullIntegration(
        SimpleNamespace(cur_task=1)
    )
    integration._final_merge_for_checkpoint(model)
    core_model = SimpleNamespace(_base_model=model, _integration=integration)

    with tempfile.TemporaryDirectory() as output_dir:
        assert _save_oftnull_merged_model(model, core_model, output_dir)
        merged_dir = os.path.join(output_dir, "merged_model")
        assert os.path.isfile(os.path.join(merged_dir, "preprocessor_config.json"))
        assert os.path.isfile(os.path.join(merged_dir, "video_preprocessor_config.json"))


class _TinyTrainingModel(PreTrainedModel):
    """Use Qwen-style visual tokens to exercise the training hooks on CPU."""

    config_class = _TinyQwenConfig

    def __init__(self, config):
        super().__init__(config)
        self.gate_proj = torch.nn.Linear(16, 4, bias=False)
        self.up_proj = torch.nn.Linear(16, 4, bias=False)
        self.processor = _FakeQwenProcessor()
        self.post_init()

    def forward(self, pixel_values, **kwargs):
        return self.gate_proj(pixel_values) * self.up_proj(pixel_values)


def test_three_task_training_and_covariance(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from backbone.shared.train.train import _finalize_deferred_cl_training
    from core.config_loader import ModelArguments, merge_method_config_into
    from core.load_model import _prepare_task_checkpoint
    from core.save_checkpoint import save_model
    from method.base.callback import CLTrainerCallback
    from method.base.cl_model import CLModel

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.manual_seed(42)
    anchor = tmp_path / "Task0_qwen3vl"
    previous = None
    for task in range(3):
        cfg = ModelArguments(cur_task=task, task_num=3, backbone="qwen3vl",
                             previous_task_model_path=previous)
        merge_method_config_into(cfg)
        cfg.oft_r = 2
        cfg.null_space_device = "cpu"
        cfg.covariance_dtype = "fp32"
        integration = OftnullIntegration(cfg)
        _prepare_task_checkpoint(cfg, integration)
        if previous:
            base = _TinyTrainingModel.from_pretrained(cfg.model_name_or_path)
        else:
            base = _TinyTrainingModel(_TinyQwenConfig(image_token_id=99))

        model = CLModel(base, integration)
        assert (base.gate_proj.null_space_default is not None) == (task > 0)
        assert (base.up_proj.null_space_default is not None) == (task > 0)
        batch = {
            "input_ids": torch.tensor([[1, 99, 99, 2, 3], [1, 99, 99, 4, 5]]),
            "attention_mask": torch.ones((2, 5), dtype=torch.long),
            "pixel_values": torch.randn(2, 5, 16),
        }
        output = tmp_path / f"Task{task}_qwen3vl"
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        trainer = SimpleNamespace(
            model=model,
            args=SimpleNamespace(per_device_train_batch_size=2, output_dir=str(output)),
            _train_batch_size=2, optimizer=optimizer, deepspeed=None,
            get_train_dataloader=lambda: [batch],
            _prepare_inputs=lambda x: x,
            compute_loss=lambda m, x: m(**x).square().mean(),
        )
        callback = CLTrainerCallback(cfg, model)
        callback.trainer = trainer
        callback.on_train_begin(None, None, None, model=model)
        assert integration._gradient_permutation_prepared
        trainer.compute_loss(model, batch).backward()
        optimizer.step()
        assert torch.count_nonzero(base.gate_proj.oft_null_r["default"])
        model.eval()
        expected = model(**batch).detach()
        _finalize_deferred_cl_training(model, trainer, cfg)
        save_model(model, trainer.args, trainer)
        restored = _TinyTrainingModel.from_pretrained(output / "merged_model")
        torch.testing.assert_close(restored(**batch), expected, atol=2e-5, rtol=2e-5)
        for modality in ("visual", "text"):
            counts = load_file(anchor / f"{modality}_num_samples.safetensors")
            assert set(counts) == {"base_model.model.gate_proj"}
            assert counts["base_model.model.gate_proj"].item() == [4, 8, 8][task]
        previous = str(output)
