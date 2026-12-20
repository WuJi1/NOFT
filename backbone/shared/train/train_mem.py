# Modified for the NOFT distribution based on Prism.
# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
# Make it more memory efficient by monkey patching the LLaMA model with FlashAttn.

# Need to call this before importing transformers.
try:
    from backbone.shared.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
except Exception as e:
    print(f"[warn] flash_attn unavailable or incompatible; use default attention. {type(e).__name__}: {e}")
    def replace_llama_attn_with_flash_attn(*args, **kwargs):
        return None

replace_llama_attn_with_flash_attn()

from backbone.shared.train.train import train

if __name__ == "__main__":
    train()
