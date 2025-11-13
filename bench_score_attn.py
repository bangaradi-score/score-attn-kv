import torch
import deepspeed
import os
from torch import nn
import gc
import time
import math 
import deepspeed.comm as dist
# import torch.distributed as dist
from deepspeed.accelerator import get_accelerator

# from deepspeed.module_inject.tp_shard import set_num_kv_heads, set_tp_grain_size
# from deepspeed.module_inject.layers import set_autotp_mode

from typing import Callable, Optional, Union, List
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.processing_utils import Unpack
from transformers.utils.deprecation import deprecate_kwarg

from score_engine.distributed.modules.tp_linear import TPLinear, TPLinearAllreduce, LmHeadTPLinearAllreduce, get_shard_size, get_shard_size_list

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from score_engine.nn.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig

from score_engine.nn.utils.utils import prepack_matrix

from score_engine.nn.modules.linear import Linear , LinearAdd
from score_engine import score_nn_cpu

from transformers import AutoConfig
# import score_ops

from score_engine import phoenix_runtime
prt = phoenix_runtime.core()
prt.set_verbose(False)
prt.enable_amx_support()
prt_ptr = prt.core_ptr()


def print_rank0(*msg):
    local_rank = dist.get_rank() if dist.is_initialized() else 0
    if local_rank != 0:
        return
    print(*msg)


# @use_kernel_forward_from_hub("RMSNorm")
class Qwen3MoeRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen3MoeRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=(torch.bfloat16)))
        self.variance_epsilon = eps
        self.prt_ptr = prt.core_ptr()

    def forward(self, hidden_states, inplace=False):
        # input_dtype = hidden_states.dtype
        # hidden_states = hidden_states.to(torch.float32)
        # variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        # return self.weight * hidden_states.to(input_dtype)
        # return torch.ops.torch_ipex.rmsnorm(
        #     hidden_states, self.weight, self.variance_epsilon, inplace
        # )
        return score_nn_cpu.rmsnorm_avx512_bf16bf16bf16_interface(
            self.prt_ptr,
            hidden_states, self.weight, self.variance_epsilon, inplace
        )

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

class Qwen3MoeRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: Qwen3MoeConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def build_cache_mask(cache_positions: torch.Tensor, max_cache_len: int) -> torch.Tensor:
    """
    cache_positions: (B, S) long/int
    Returns: (B, S, K) bf16 with {0, -inf}, where K = max_cache_len (static)
    """
    # print(cache_positions.shape)
    B, S = cache_positions.shape
    K = max_cache_len

    # (K,)
    positions = torch.arange(K, device=cache_positions.device, dtype=cache_positions.dtype)

    # (B, S, K) bool
    mask_bool = positions.view(1, 1, K) <= cache_positions.unsqueeze(-1)

    # Allocate once, then fill in-place (no scalar tensor creations)
    out = torch.empty(B, S, K, dtype=torch.bfloat16, device=cache_positions.device)
    out.fill_(-torch.inf)
    out.masked_fill_(mask_bool, 0)  # valid positions -> 0, rest stays -inf
    return out

def _all_reduce(self):
    dist.inference_all_reduce(self, async_op=False)
    return self

def is_distributed_mode():
    if dist.is_available() and dist.is_initialized():
        return True
    for key in ("LOCAL_RANK", "WORLD_SIZE", "RANK", "MASTER_ADDR", "MASTER_PORT", "WORLD_INFO"):
        if key in os.environ:
            return True
    return False

def repeat_kv_proj_weights(
    kv_weight: torch.Tensor, 
    num_attention_heads: int, 
    num_key_value_heads: int
) -> torch.Tensor:
    """
    Repeat key/value projection weights to match the number of attention heads.
    Used for Grouped Query Attention (GQA) and Multi-Query Attention (MQA).
    
    Args:
        kv_weight: Weight tensor of shape [num_key_value_heads * head_dim, hidden_dim]
        num_attention_heads: Total number of attention heads (must be divisible by num_key_value_heads)
        num_key_value_heads: Number of KV heads
    
    Returns:
        Repeated KV weight of shape [num_attention_heads * head_dim, hidden_dim]
        
    Example:
        If num_attention_heads=32, num_key_value_heads=8, each KV head is repeated 4 times
    """
    # Validate inputs
    assert num_attention_heads % num_key_value_heads == 0, \
        f"num_attention_heads ({num_attention_heads}) must be divisible by " \
        f"num_key_value_heads ({num_key_value_heads})"
    
    assert kv_weight.size(0) % num_key_value_heads == 0, \
        f"Invalid kv_weight shape {kv_weight.shape} for {num_key_value_heads} KV heads"
    
    head_dim = kv_weight.size(0) // num_key_value_heads
    hidden_dim = kv_weight.size(1)
    
    # Reshape to [num_key_value_heads, head_dim, hidden_dim]
    kv_weight_reshaped = kv_weight.view(num_key_value_heads, head_dim, hidden_dim)
    
    # Calculate repetition factor
    n_rep = num_attention_heads // num_key_value_heads
    
    # Repeat each KV head n_rep times
    # Result shape: [num_attention_heads, head_dim, hidden_dim]
    repeated = kv_weight_reshaped.repeat_interleave(n_rep, dim=0)
    
    # Flatten back to [num_attention_heads * head_dim, hidden_dim]
    return repeated.reshape(num_attention_heads * head_dim, hidden_dim)

class Qwen3MoeAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        # self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.head_dim = config.head_dim
        # self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.distributed = dist.is_initialized() and self.world_size > 1



        self.q_proj = nn.Linear(
        config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        
        # linear-add change
        if self.distributed:
             self.o_proj = TPLinearAllreduce(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias,
            group=None,
            gather_output = False,
            device = "cpu",
            dtype = torch.bfloat16,
            num_kv_heads=config.num_key_value_heads,
            attention_heads=config.num_attention_heads,
            head_dim=self.head_dim,
            )
        else:
            self.o_proj = LinearAdd(
                config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
            )
        
        
        self.qkv_proj = Linear(
            config.hidden_size, 
            config.num_attention_heads//self.world_size * self.head_dim + config.num_key_value_heads//self.world_size * self.head_dim * 2,
            bias=config.attention_bias
        )

        # self.num_attention_heads = config.num_attention_heads // self.world_size
        # self.num_key_value_heads = config.num_key_value_heads // self.world_size

        self.num_attention_heads = config.num_attention_heads 
        self.num_key_value_heads = config.num_key_value_heads 

        self.prt_ptr = prt.core_ptr()

        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.sliding_window = getattr(config, "sliding_window", None)

  
        # self.num_key_value_groups already defined above
        # self.head_dim already defined above
        self.hidden_size = config.hidden_size
        self.max_cache_len = config.max_cache_len

        self.q_rmsnorm_wei = None
        self.k_rmsnorm_wei = None
        self.q_rmsnorm_epsilon = None
        self.k_rmsnorm_epsilon = None
        self.buffer = None

        self.qkv_weight = None

        self.cache_position = torch.tensor(0, dtype=torch.long)

        key_cache = torch.randn(config.num_hidden_layers, self.num_key_value_heads, 1, self.max_cache_len, self.head_dim, dtype=torch.bfloat16)
        value_cache = torch.randn(config.num_hidden_layers, self.num_key_value_heads, 1, self.max_cache_len, self.head_dim, dtype=torch.bfloat16)
        self.kv_cache = (key_cache, value_cache)

        self.bs = config.batch_size

    def prepack_qkv(self):

        torch.manual_seed(0)

        q_weight = torch.randn(self.config.num_attention_heads * self.head_dim, self.config.hidden_size, dtype= torch.bfloat16).to("cpu")
        k_weight = torch.randn(self.config.num_key_value_heads * self.head_dim, self.config.hidden_size, dtype= torch.bfloat16).to("cpu")
        v_weight = torch.randn(self.config.num_key_value_heads * self.head_dim, self.config.hidden_size, dtype= torch.bfloat16).to("cpu")
        o_weight = torch.randn(self.config.hidden_size, self.config.num_attention_heads * self.head_dim, dtype= torch.bfloat16).to("cpu")

        self.q_proj.weight = nn.Parameter(q_weight)
        self.k_proj.weight = nn.Parameter(k_weight)
        self.v_proj.weight = nn.Parameter(v_weight)
        self.o_proj.weight = nn.Parameter(o_weight)

        
        if self.world_size <= self.num_key_value_heads:
            shard_list_q_proj = get_shard_size_list(self.q_proj.weight.shape[0], self.world_size, name="q_proj", tp_grain_size=32, num_kv_heads=self.num_key_value_heads)
            shard_list_k_proj = get_shard_size_list(self.k_proj.weight.shape[0], self.world_size, name="k_proj", tp_grain_size=32, num_kv_heads=self.num_key_value_heads)
            shard_list_v_proj= get_shard_size_list(self.v_proj.weight.shape[0], self.world_size, name="v_proj", tp_grain_size=32, num_kv_heads=self.num_key_value_heads)
            shard_size_q_proj = get_shard_size(self.q_proj.weight.shape[0], self.world_size, name="q_proj", tp_grain_size=32, num_kv_heads=self.num_key_value_heads)
            shard_size_k_proj = get_shard_size(self.k_proj.weight.shape[0], self.world_size, name="k_proj", tp_grain_size=32, num_kv_heads=self.num_key_value_heads)
            shard_size_v_proj = get_shard_size(self.v_proj.weight.shape[0], self.world_size, name="v_proj", tp_grain_size=32, num_kv_heads=self.num_key_value_heads)
            shard_offset_q_proj = sum(shard_list_q_proj[:self.rank])
            shard_offset_k_proj = sum(shard_list_k_proj[:self.rank])
            shard_offset_v_proj = sum(shard_list_v_proj[:self.rank])
            print_rank0(f"Shard size for q_proj_proj: {shard_size_q_proj}, offset: {shard_offset_q_proj}")
            print_rank0(f"Shard size for k_proj: {shard_size_k_proj}, offset: {shard_offset_k_proj}")
            print_rank0(f"Shard size for v_proj: {shard_size_v_proj}, offset: {shard_offset_v_proj}")
            print_rank0(f"Shard list for q_proj: {shard_list_q_proj}")
            print_rank0(f"Shard list for k_proj: {shard_list_k_proj}")
            print_rank0(f"Shard list for v_proj: {shard_list_v_proj}")

                # Stack the weights of q_proj, k_proj, and v_proj into qkv_proj
            q_weight = self.q_proj.weight.clone()  # [num_attention_heads * head_dim, hidden_size]
            k_weight = self.k_proj.weight.clone()  # [num_key_value_heads * head_dim, hidden_size]
            v_weight = self.v_proj.weight.clone()  # [num_key_value_heads * head_dim, hidden_size]
            
            # Concatenate the weights along the output dimension (dim=0)
            qkv_weight = torch.cat([q_weight[shard_offset_q_proj:shard_offset_q_proj+shard_size_q_proj, :], k_weight[shard_offset_k_proj:shard_offset_k_proj+shard_size_k_proj, :], v_weight[shard_offset_v_proj:shard_offset_v_proj+shard_size_v_proj, :]], dim=0)
            self.group_size = self.num_attention_heads // self.num_key_value_heads
            self.num_key_value_heads = (self.num_key_value_heads // self.world_size) + (1 if self.rank < (self.num_key_value_heads % self.world_size) else 0)
            self.num_attention_heads = self.group_size * self.num_key_value_heads


        elif self.world_size % self.num_key_value_heads == 0:
            # kv_replication = self.world_size // self.num_key_value_heads #-> 8//4=2
            # kv_group_id = self.rank // kv_replication #-> 0, 0, 1, 1, 2, 2, 3, 3
            # kv_rank_in_group = self.rank % kv_replication
            
            # # Each rank gets the same KV head within its group
            # kv_start = kv_group_id * self.head_dim
            # kv_end = (kv_group_id + 1) * self.head_dim
            
            # # But different Q heads based on global rank
            # q_per_rank = self.num_attention_heads // self.world_size
            # q_start = self.rank * q_per_rank * self.head_dim
            # q_end = (self.rank + 1) * q_per_rank * self.head_dim
            
            # # Extract weights
            # q_weight_shard = self.q_proj.weight[q_start:q_end, :].clone()
            # k_weight_shard = self.k_proj.weight[kv_start:kv_end, :].clone()  # Replicated
            # v_weight_shard = self.v_proj.weight[kv_start:kv_end, :].clone()  # Replicated
            
            # # Concatenate and prepack
            # qkv_weight = torch.cat([q_weight_shard, k_weight_shard, v_weight_shard], dim=0)
            
            # # Update local head counts
            # self.num_attention_heads = q_per_rank
            # self.num_key_value_heads = 1
            # # self.kv_group_id = kv_group_id
            # # self.kv_replication = kv_replication
            # self.group_size = self.num_attention_heads // self.num_key_value_heads

            # world_size > num_key_value_heads: KV replication mode
            kv_replication = self.world_size // self.num_key_value_heads #-> 6//4=1 # 12//4 = 3
            kv_group_id = self.rank // kv_replication #-> 0, 1, 2, 3, 4, 5 # 0,0,0,1,1,1,2,2,2,3,3,3
            # kv_rank_in_group = self.rank % kv_replication #-> 0, 0, 0, 0, 0, 0

            # kv_base_per_head = self.world_size // self.num_key_value_heads #-> 6//4=1 # 12//4 = 3
            # kv_remainder = self.world_size % self.num_key_value_heads #`-> 6%4=2 # 12%4=0

            # # Assign each rank to a KV head, with remainder handling
            # kv_group_id = min(self.rank // (kv_base_per_head + 1), self.num_key_value_heads - 1) # 
            # if self.rank < (kv_remainder * (kv_base_per_head + 1)):
            #     kv_group_id = self.rank // (kv_base_per_head + 1)
            # else:
            #     kv_group_id = (self.rank - kv_remainder) // kv_base_per_head
            
            # KV head selection (same for all ranks in a group)
            kv_start = kv_group_id * self.head_dim
            kv_end = (kv_group_id + 1) * self.head_dim
            
            # Q head distribution with remainder handling
            q_base_per_rank = self.num_attention_heads // self.world_size #-> 32//6=5 #32//12 = 2
            q_remainder = self.num_attention_heads % self.world_size #-> 32%6=2 # 32%12=8
            q_heads_for_this_rank = q_base_per_rank + (1 if self.rank < q_remainder else 0) #-> 6,6,5,5,5,5 # 3,3,3,3,3,3,3,3,2,2,2,2,2
            
            # Calculate Q offset (cumulative sum approach)
            extra_heads_before = min(self.rank, q_remainder)
            q_offset = self.rank * q_base_per_rank + extra_heads_before
            
            q_start = q_offset * self.head_dim
            q_end = (q_offset + q_heads_for_this_rank) * self.head_dim

            print(f"Rank {self.rank}: kv_group_id={kv_group_id}, kv_start={kv_start}, kv_end={kv_end}, q_heads_for_this_rank={q_heads_for_this_rank}, q_start={q_start}, q_end={q_end}")
            
            # Extract weight shards
            q_weight_shard = self.q_proj.weight[q_start:q_end, :].clone()
            k_weight_shard = self.k_proj.weight[kv_start:kv_end, :].clone()
            v_weight_shard = self.v_proj.weight[kv_start:kv_end, :].clone()
            
            qkv_weight = torch.cat([q_weight_shard, k_weight_shard, v_weight_shard], dim=0)
            
            # Update local head counts (RANK-SPECIFIC!)
            self.num_attention_heads = q_heads_for_this_rank
            self.num_key_value_heads = 1
            self.group_size = self.num_attention_heads // self.num_key_value_heads

        # elif self.world_size == 6:
        #     q_head_dist_list = [8, 8, 4, 4, 4, 4]
        #     kv_head_dist_list = [0, 1, 2, 2, 3, 3]

        #     kv_group_id = kv_head_dist_list[self.rank]
        #     kv_start = kv_group_id * self.head_dim
        #     kv_end = (kv_group_id + 1) * self.head_dim
        #     q_heads_for_this_rank = q_head_dist_list[self.rank]
        #     q_start = sum(q_head_dist_list[:self.rank]) * self.head_dim
        #     q_end = q_start + q_heads_for_this_rank * self.head_dim

        #     # Extract weight shards
        #     q_weight_shard = self.q_proj.weight[q_start:q_end, :].clone()
        #     k_weight_shard = self.k_proj.weight[kv_start:kv_end, :].clone()
        #     v_weight_shard = self.v_proj.weight[kv_start:kv_end, :].clone()
        #     qkv_weight = torch.cat([q_weight_shard, k_weight_shard, v_weight_shard], dim=0)
        #     # Update local head counts (RANK-SPECIFIC!)
        #     self.num_attention_heads = q_heads_for_this_rank
        #     self.num_key_value_heads = 1
        #     self.group_size = self.num_attention_heads // self.num_key_value_heads

        else:

            k_weight = self.k_proj.weight.clone()  # [num_key_value_heads * head_dim, hidden_size]
            v_weight = self.v_proj.weight.clone()  # [num_key_value_heads * head_dim, hidden_size]
            repeated_k_weight = repeat_kv_proj_weights(k_weight, self.num_attention_heads, self.num_key_value_heads)
            repeated_v_weight = repeat_kv_proj_weights(v_weight, self.num_attention_heads, self.num_key_value_heads)

            # Q head distribution with remainder handling
            q_base_per_rank = self.num_attention_heads // self.world_size #-> 32//6=5 #32//12 = 2
            q_remainder = self.num_attention_heads % self.world_size #-> 32%6=2 # 32%12=8
            q_heads_for_this_rank = q_base_per_rank + (1 if self.rank < q_remainder else 0) #-> 6,6,5,5,5,5 # 3,3,3,3,3,3,3,3,2,2,2,2,2
            
            # Calculate Q offset (cumulative sum approach)
            extra_heads_before = min(self.rank, q_remainder)
            q_offset = self.rank * q_base_per_rank + extra_heads_before
            
            q_start = q_offset * self.head_dim
            q_end = (q_offset + q_heads_for_this_rank) * self.head_dim

            # print(f"Rank {self.rank}: kv_group_id={kv_group_id}, kv_start={kv_start}, kv_end={kv_end}, q_heads_for_this_rank={q_heads_for_this_rank}, q_start={q_start}, q_end={q_end}")
            
            # Extract weight shards
            q_weight_shard = self.q_proj.weight[q_start:q_end, :].clone()
            # k_weight_shard = self.k_proj.weight[kv_start:kv_end, :].clone()
            k_weight_shard = repeated_k_weight[q_start:q_end, :].clone()
            # v_weight_shard = self.v_proj.weight[kv_start:kv_end, :].clone()
            v_weight_shard = repeated_v_weight[q_start:q_end, :].clone()
            
            qkv_weight = torch.cat([q_weight_shard, k_weight_shard, v_weight_shard], dim=0)
            
            # Update local head counts (RANK-SPECIFIC!)
            self.num_attention_heads = q_heads_for_this_rank
            self.num_key_value_heads = q_heads_for_this_rank
            self.group_size = self.num_attention_heads // self.num_key_value_heads


        
        # q -> 16 , 8,  8
        # k -> 2 , 1 , 1

        #k = 3, 3, 2
        #q = 12, 12 , 8
        # k = 32 , 4
        # v =32, 4

        # q-> 4 , 4, 4, 4, 4, 4, 4, 4
        # k->  (4), 1, 1, 1, 1, 1, 1, 1



        

        



        # qkv_weight = torch.cat([q_weight[self.rank * (self.q_proj.weight.shape[0]//self.world_size) : (self.rank + 1) * (self.q_proj.weight.shape[0]//self.world_size), :], k_weight[self.rank * (self.k_proj.weight.shape[0]//self.world_size) : (self.rank + 1) * (self.k_proj.weight.shape[0]//self.world_size), :], v_weight[self.rank * (self.v_proj.weight.shape[0]//self.world_size) : (self.rank + 1) * (self.v_proj.weight.shape[0]//self.world_size), :]], dim=0)
        qkv_weight_clone = qkv_weight.clone().detach().to(torch.bfloat16)

        
        # self.qkv_proj.weight = nn.Parameter(qkv_weight)
        # Prepack the merged weight
        # self.qkv_proj.prepack_weight()
     
        print(f"rank {self.rank} num_attention_heads: {self.num_attention_heads}, num_key_value_heads: {self.num_key_value_heads}")

        BS=self.bs
        S=self.max_cache_len
        NQH = self.num_attention_heads
        NKVH = self.num_key_value_heads
        HD = self.head_dim
        HS = self.hidden_size
        # GS = self.num_key_value_groups
        GS = self.group_size

        # Reshape the concatenated weights for grouped processing
        Q_wei = qkv_weight_clone[:NQH*HD, :].view(NKVH, GS * HD, HS)
        K_wei = qkv_weight_clone[NQH*HD:NQH*HD+NKVH*HD, :].view(NKVH, HD, HS)
        V_wei = qkv_weight_clone[NQH*HD+NKVH*HD:, :].view(NKVH, HD, HS)

        QKV_wei_stacked = torch.cat([Q_wei, K_wei, V_wei], dim=1)
        prepacked_QKV_wei = torch.stack([
            prepack_matrix(QKV_wei_stacked[i].t().contiguous(), (GS + 2) * HD, HS) for i in range(NKVH)
        ])

        self.qkv_weight = nn.Parameter(prepacked_QKV_wei)

        self.q_rmsnorm_wei = self.q_norm.weight
        self.k_rmsnorm_wei = self.k_norm.weight
        self.q_rmsnorm_epsilon = self.q_norm.variance_epsilon
        self.k_rmsnorm_epsilon = self.k_norm.variance_epsilon

        dtype_w_bf16 = 2
        dtype_w_fp32 = 4
        numel_cache_line_bf16 = 64 // dtype_w_bf16
        numel_cache_line_fp32 = 64 // dtype_w_fp32

        tile_M_qkv = 1
        tile_N_qkv = 32  # Match the C++ code which uses 32, not 16
        tile_K_qkv = 1024
        C_fp32_rows_qkv = tile_M_qkv
        C_fp32_cols_qkv = tile_N_qkv
        pad_c_fp32_qkv = int(((C_fp32_cols_qkv-1) // numel_cache_line_fp32 + 1) * numel_cache_line_fp32 - C_fp32_cols_qkv)
        ldc_fp32_qkv = int((C_fp32_cols_qkv + pad_c_fp32_qkv)*dtype_w_fp32)
        # buffer = torch.empty(NKVH, BS, (GS + 2) * HD, dtype=torch.bfloat16, device='cpu')
        # C_fp32_all_buffer = torch.empty(ldc_fp32_qkv * C_fp32_cols_qkv * int(os.environ['OMP_NUM_THREADS']) * 2, dtype=torch.bfloat16, device='cpu')
        # Extend buffer to include C_fp32_all_buffer size - ensure proper alignment
        output_buffer_size = NKVH * BS * S * (GS + 2) * HD
        attn_weights_buffer_size = NKVH * BS * S * GS * self.max_cache_len
        c_fp32_buffer_size = (ldc_fp32_qkv * C_fp32_rows_qkv * int(os.environ['OMP_NUM_THREADS'])) // dtype_w_bf16
        total_buffer_size = output_buffer_size + attn_weights_buffer_size + c_fp32_buffer_size
        # Add some padding to prevent buffer overruns
        total_buffer_size = int(total_buffer_size * 1.2)  # 20% padding
        self.buffer = torch.empty(total_buffer_size, dtype=torch.bfloat16, device='cpu')

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[tuple[torch.Tensor]] = None,
        cache_position: Optional[torch.LongTensor] = None,
        residual: Optional[torch.Tensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        
        # tic = perf_counter()
        
        # input_shape = hidden_states.shape[:-1]
        # hidden_shape = (*input_shape, -1, self.head_dim)
        cos, sin = position_embeddings

        # seq_len = hidden_shape[1]

        # seq_info = past_key_values
        seq_info = torch.tensor(1024, dtype=torch.long)

        # print("cache position before : ", self.cache_position)

        # result = score_nn_cpu.decodefa_qwen3moe_interface(
        #     0, # done layer_idx, since kv cache is already being passed layer wise...
        #     hidden_states, # done
        #     self.qkv_weight, # done
        #     self.q_rmsnorm_wei, self.k_rmsnorm_wei, # done 
        #     self.q_rmsnorm_epsilon, self.k_rmsnorm_epsilon, # done 
        #     self.kv_cache[0], self.kv_cache[1], # done 0 : key, 1 : value
        #     # past_keys, past_values, # done 0 : key, 1 : value
        #     seq_info, # done
        #     # attention_mask_bf16, # not used rn.
        #     attention_mask, # done
        #     self.max_cache_len, sin, cos, # done
        #     1, # BS, hardcoded 
        #     # seq_len, self.head_dim, # done 
        #     # hidden_states.shape[1], 
        #     self.head_dim, # done seq_len, head_dim
        #     self.hidden_size, self.num_attention_heads, self.num_key_value_heads, # done
        #     self.buffer # done
        # )

        result = score_nn_cpu.decodefa_qwen3moe_nobarrier_interface(
            0, # done layer_idx, since kv cache is already being passed layer wise...
            hidden_states, # done
            self.qkv_weight, # done
            self.q_rmsnorm_wei, self.k_rmsnorm_wei, # done 
            self.q_rmsnorm_epsilon, self.k_rmsnorm_epsilon, # done 
            self.kv_cache[0], self.kv_cache[1], # done 0 : key, 1 : value
            # past_keys, past_values, # done 0 : key, 1 : value
            seq_info, # done
            # attention_mask_bf16, # not used rn.
            attention_mask, # done
            self.max_cache_len, sin, cos, # done
            1, # BS, hardcoded 
            # seq_len, self.head_dim, # done 
            # hidden_states.shape[1], 
            self.head_dim, # done seq_len, head_dim
            self.hidden_size, self.num_attention_heads, self.num_key_value_heads, # done
            self.buffer # done
        )

        # print("cache position after : ", self.cache_position)

        # self.cache_position += seq_len
        # self.cache_position += hidden_shape[1]

        # result = self.buffer[:self.num_key_value_heads * 1 * seq_info * self.num_key_value_groups * self.head_dim]
        # result = result.reshape(1, seq_info, self.num_key_value_heads * self.num_key_value_groups * self.head_dim)


        # attn_output = result

        # attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        if self.distributed:
            # attn_output = self.o_proj(attn_output)
            attn_output = self.o_proj(self.prt_ptr, result)
            attn_output = attn_output + residual
            
        else:
            attn_output = self.o_proj(self.prt_ptr, (result, residual))
        # attn_output = self.o_proj(attn_output)

        return (attn_output, past_key_values)

class model_attn(nn.Module):
    def __init__(self, model_id: str, config: AutoConfig):
        super().__init__()
        self.model_id = model_id
        self.config = config

        self.attn = Qwen3MoeAttention(self.config, 0)

    
    def forward(self, hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: Optional[torch.Tensor],
                position_ids: Optional[torch.LongTensor],
                past_key_values: Optional[tuple[torch.Tensor]],
                cache_position: Optional[torch.LongTensor],
                residual: Optional[torch.Tensor],
                **kwargs: Unpack[FlashAttentionKwargs]
                ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.trace_attn is not None:
            tic = time.perf_counter ()
            out = self.trace_attn(hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, residual, **kwargs)
            toc = time.perf_counter()
            print_rank0("Trace attn time: ", toc - tic, " seconds")
        else:
            tic = time.perf_counter()
            out = self.attn(hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, residual, **kwargs)
            toc = time.perf_counter()
            print_rank0("Attn time: ", toc - tic, " seconds")
        return out

def clear_cache():
    return torch.sum(torch.randn(10000, 1000, dtype=torch.bfloat16))

if __name__=="__main__" and __package__ is None:
    __package__ = "score_engine.tests"

    import argparse
    
    parser = argparse.ArgumentParser(description='Benchmark attention module')
    parser.add_argument('--model_id', type=str, default="Qwen/Qwen3-30B-A3B", 
                        help='Model ID to use for benchmarking')
    parser.add_argument('--batch_size', type=int, default=1, 
                        help='Batch size for input tensors')
    parser.add_argument('--local_rank', type=int, default=0, 
                        help='Local rank for distributed inference')
    
    args = parser.parse_args()
    
    if is_distributed_mode():
        # print_rank0("Using distributed inference backend",get_accelerator().communication_backend_name())
        # exit(0)
        deepspeed.init_distributed(get_accelerator().communication_backend_name())

        ds_comm = torch.library.Library("deepspeed_comm", "DEF")
        ds_comm.define("all_reduce(Tensor self) -> Tensor")
        ds_comm_lib_cpu = torch.library.Library("deepspeed_comm", "IMPL", "CPU")
        ds_comm_lib_cpu.impl("all_reduce", _all_reduce)

        get_accelerator().empty_cache()
        gc.collect()
        deepspeed.runtime.utils.see_memory_usage("pre-from-pretrained", force=True)

    else:
        print_rank0("Not using distributed inference")
    
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    print_rank0(f"rank = {rank}, world_size = {world_size}")


    # model_id = "Qwen/Qwen3-30B-A3B"
    model_id = args.model_id
    batch_size = args.batch_size
    config = AutoConfig.from_pretrained(
        model_id,
        torchscript=False,
        trust_remote_code=True,
    )

    config.batch_size = batch_size
    config.max_cache_len = 4096
    rotary_emb = Qwen3MoeRotaryEmbedding(config=config)

    models = []

    NUM_MODELS = 1
    NUM_ITERATIONS = 100
    
    for i in range(NUM_MODELS):
        model = model_attn(model_id, config)

        model.to("cpu")
        model.eval()

        model.attn.prepack_qkv()

        models.append(model)

        model.trace_attn = None

    torch.manual_seed(0)

    hidden_states = torch.randn(batch_size, 1, config.hidden_size, dtype= torch.bfloat16).to("cpu")
    residual = torch.randn(batch_size, 1, config.hidden_size, dtype= torch.bfloat16).to("cpu")
    position_ids = torch.arange(0, config.max_cache_len, dtype=torch.long).unsqueeze(0).to("cpu")
    # attention_mask = torch.ones(1, 1, 1024, 1024, dtype=torch.bool).to("cpu")
    cache_position = torch.arange(0, config.max_cache_len, dtype=torch.long).to("cpu")
    
    seq_info = torch.tensor(0, dtype=torch.long) 
    position_embeddings = rotary_emb(hidden_states, position_ids)
    attention_mask = build_cache_mask(position_ids, config.max_cache_len)

    past_key_values = seq_info

    #use jit trace to get the output
    model.trace_attn = None
    # trace_attn = torch.jit.trace(model.attn.forward,
    #                                   example_kwarg_inputs={
    #                                     "hidden_states": hidden_states,
    #                                     "position_embeddings": position_embeddings,
    #                                     "attention_mask": attention_mask,
    #                                     "past_key_values": past_key_values,
    #                                     "cache_position": cache_position,
    #                                     "residual": residual},
    #                                   strict=False,
    #                                   check_trace=False)
    # trace_attn = torch.jit.freeze(trace_attn)
    # model.trace_attn = trace_attn
    for i in range(NUM_ITERATIONS):
        out = models[i%NUM_MODELS](hidden_states, position_embeddings, attention_mask, position_ids, past_key_values, cache_position, residual)
        # clear_cache()
    print_rank0("Output: ", out[0], out[1])
    if is_distributed_mode():
        dist.destroy_process_group()


    # batch , processes ,  235b or 30b , (SpR, EMR, 2s GnR, 4s GnR) (4 -> 9-> 17 )  


