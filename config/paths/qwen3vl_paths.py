"""Qwen3-VL includes its visual encoder and merger in the checkpoint."""
from .common import CHECKPOINT_DIR, CLIP_PATH, DEEPSPEED_CONFIG, local_path

BASE_MODEL_PATH = local_path("NOFT_QWEN_PATH", "models/Qwen3-VL-8B-Instruct")
VISION_TOWER_PATH = BASE_MODEL_PATH
ROUTING_VISION_TOWER_PATH = CLIP_PATH
PRETRAIN_MM_PROJECTOR = ""
LOAD_VISION_TOWER_SEPARATELY = False
