"""Paths for LLaVA-v1.5-7B and its CLIP tower."""
from .common import CHECKPOINT_DIR, CLIP_PATH, DEEPSPEED_CONFIG, local_path

BASE_MODEL_PATH = local_path("NOFT_LLAVA_PATH", "models/llava-v1.5-7b")
VISION_TOWER_PATH = ROUTING_VISION_TOWER_PATH = CLIP_PATH
PRETRAIN_MM_PROJECTOR = local_path("NOFT_PROJECTOR_PATH", f"{BASE_MODEL_PATH}/mm_projector.bin")
