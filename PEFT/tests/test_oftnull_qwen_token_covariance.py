from types import SimpleNamespace

import torch

from config.backbone.constants import IMAGE_TOKEN_INDEX
from method.custom.oftnull.integration import OftnullIntegration


class _QwenModel:
    config = SimpleNamespace(
        model_type="qwen3_vl",
        image_token_id=99,
        video_token_id=100,
    )


class _LlavaModel:
    config = SimpleNamespace(
        model_type="llava",
        tokenizer_model_max_length=None,
        tokenizer_padding_side="right",
    )

    @staticmethod
    def get_vision_tower():
        return SimpleNamespace(num_patches=2)


def _integration(backbone):
    return OftnullIntegration(
        SimpleNamespace(backbone=backbone, covariance_dtype="fp32")
    )


def test_qwen_masks_native_visual_tokens_and_only_drops_first_valid_text_token():
    integration = _integration("qwen3vl")
    input_ids = torch.tensor(
        [
            [1, 2, 99, 99, 3, 0],
            [0, 1, 100, 4, 5, 0],
        ]
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 0],
        ],
        dtype=torch.bool,
    )

    integration._build_modality_masks(
        _QwenModel(), input_ids, attention_mask, images=None
    )

    assert torch.equal(
        integration._modality_masks["visual"],
        torch.tensor(
            [
                [0, 0, 1, 1, 0, 0],
                [0, 0, 1, 0, 0, 0],
            ],
            dtype=torch.bool,
        ),
    )
    assert torch.equal(
        integration._modality_masks["text"],
        torch.tensor(
            [
                [0, 1, 0, 0, 1, 0],
                [0, 0, 0, 1, 1, 0],
            ],
            dtype=torch.bool,
        ),
    )


def test_qwen_covariance_hook_excludes_global_first_token_but_keeps_visual_start():
    integration = _integration("qwen3vl")
    input_ids = torch.tensor([[1, 99, 99, 2]])
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    integration._build_modality_masks(
        _QwenModel(), input_ids, attention_mask, images=None
    )
    integration._force_covariance_capture = True
    module = torch.nn.Linear(2, 2, bias=False)
    features = torch.tensor(
        [[[1000.0, 1000.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0]]]
    )

    integration._make_covariance_hook("proj")(module, (features,), None)

    expected_visual = features[0, 1:3].T @ features[0, 1:3]
    expected_text = features[0, 3:].T @ features[0, 3:]
    assert torch.equal(integration._cov_inputs["visual"]["proj"], expected_visual)
    assert torch.equal(integration._cov_inputs["text"]["proj"], expected_text)
    assert integration._cov_counts["visual"]["proj"].item() == 2
    assert integration._cov_counts["text"]["proj"].item() == 1


def test_llava_mask_path_keeps_its_first_text_token_unchanged():
    integration = _integration("llava")
    input_ids = torch.tensor([[10, IMAGE_TOKEN_INDEX, 20]])

    integration._build_modality_masks(
        _LlavaModel(),
        input_ids,
        torch.ones_like(input_ids, dtype=torch.bool),
        images=torch.ones(1, 3, 2, 2),
    )

    assert torch.equal(
        integration._modality_masks["visual"],
        torch.tensor([[0, 1, 1, 0]], dtype=torch.bool),
    )
    assert torch.equal(
        integration._modality_masks["text"],
        torch.tensor([[1, 0, 0, 1]], dtype=torch.bool),
    )
