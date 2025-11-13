import torch
from transformers import AutoConfig

config = AutoConfig.from_pretrained("Qwen/Qwen3-30B-A3B", torchscript=False, trust_remote_code=True)

print(config)

# weights to save : 
# q_proj.weight
# k_proj.weight
# v_proj.weight
# o_proj.weight

# kv cache weights initialization