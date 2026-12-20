"""Qwen3-VL-8B backbone constants."""

CHECKPOINT_SUFFIX = "_qwen3vl"
DEFAULT_CONV_MODE = "qwen3vl"

# The auxiliary CLIP towers used by PRISM keep their original embedding size.
ROUTING_FEATURE_DIM = 768
CLIP_FEATURE_DIM = ROUTING_FEATURE_DIM

# Qwen3-VL-8B uses the dense 36-layer Qwen3 language model.
NUM_HIDDEN_LAYERS = 36

# Qwen3-VL owns its visual encoder/projector.  Training uses
# these bounds, including when loading processor metadata from older models.
MIN_PIXELS = 16 * 32 * 32
MAX_PIXELS = 576 * 32 * 32


def processor_resolution_kwargs(
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> dict:
    """Return the Qwen processor's effective dynamic-resolution bounds."""
    return {
        "min_pixels": int(min_pixels),
        "max_pixels": int(max_pixels),
    }

TRAIN_BACKBONE_FLAGS = {
    "version": "qwen3vl",
    "mm_projector_type": "native",
    "mm_vision_select_layer": "-1",
    "mm_use_im_start_end": "False",
    "mm_use_im_patch_token": "False",
    "image_aspect_ratio": "dynamic",
    "min_pixels": str(MIN_PIXELS),
    "max_pixels": str(MAX_PIXELS),
}
