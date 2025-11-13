import torch
from torch import nn
from typing import Optional, Callable
from transformers.processing_utils import Unpack
from transformers.utils.deprecation import deprecate_kwarg
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.utils import TransformersKwargs
from transformers.cache_utils import Cache, StaticCache
import time
import argparse
import gc

from transformers.models.qwen3_moe.configuration_qwen3_moe import Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRMSNorm
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers import AutoConfig
from utils import build_cache_mask_4d


def print_rank0(*msg):
    print(*msg)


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


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    # Ensure both tensors have the same dtype for matmul
    attn_output = torch.matmul(attn_weights.to(value_states.dtype), value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class Qwen3MoeAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen3MoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # unlike olmo, only on the head dim!
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)  # thus post q_norm does not need reshape
        self.sliding_window = getattr(config, "sliding_window", None)

    def initialize_weights(self):
        """Initialize weights with proper dtype (bfloat16) to match input tensors"""
        torch.manual_seed(0)
        
        # Initialize all linear layer weights to bfloat16
        with torch.no_grad():
            self.q_proj.weight.data = torch.randn_like(self.q_proj.weight, dtype=torch.bfloat16)
            self.k_proj.weight.data = torch.randn_like(self.k_proj.weight, dtype=torch.bfloat16)
            self.v_proj.weight.data = torch.randn_like(self.v_proj.weight, dtype=torch.bfloat16)
            self.o_proj.weight.data = torch.randn_like(self.o_proj.weight, dtype=torch.bfloat16)
            
            if self.q_proj.bias is not None:
                self.q_proj.bias.data = torch.zeros_like(self.q_proj.bias, dtype=torch.bfloat16)
            if self.k_proj.bias is not None:
                self.k_proj.bias.data = torch.zeros_like(self.k_proj.bias, dtype=torch.bfloat16)
            if self.v_proj.bias is not None:
                self.v_proj.bias.data = torch.zeros_like(self.v_proj.bias, dtype=torch.bfloat16)
            if self.o_proj.bias is not None:
                self.o_proj.bias.data = torch.zeros_like(self.o_proj.bias, dtype=torch.bfloat16)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Ensure tensors remain in bfloat16 after RoPE
        query_states = query_states.to(torch.bfloat16)
        key_states = key_states.to(torch.bfloat16)

        if past_key_values is not None:
            print(f"Before cache update - key_states shape: {key_states.shape}, dtype: {key_states.dtype}")
            print(f"Cache position: {cache_position}")
            print(f"Cache keys shape: {past_key_values.layers[self.layer_idx].keys.shape}, dtype: {past_key_values.layers[self.layer_idx].keys.dtype}")
            
            # The StaticCache seems to have wrong dimension indexing. Let's manually update the cache
            # Cache shape: [batch, max_cache_len, num_heads, head_dim] = [1, 4096, 4, 128]
            # Our tensors: [batch, num_heads, seq_len, head_dim] = [1, 4, 1, 128]
            # We need to transpose our tensors to [batch, seq_len, num_heads, head_dim] = [1, 1, 4, 128]
            
            key_states_for_cache = key_states.transpose(1, 2)  # [1, 1, 4, 128]
            value_states_for_cache = value_states.transpose(1, 2)  # [1, 1, 4, 128]
            
            print(f"key_states_for_cache shape: {key_states_for_cache.shape}")
            
            # Manually update the cache using the fallback approach
            cache_layer = past_key_values.layers[self.layer_idx]
            # Both cache and tensors should now be in bfloat16
            cache_layer.keys[:, cache_position] = key_states_for_cache
            cache_layer.values[:, cache_position] = value_states_for_cache
            
            # Return the full cache for attention computation, transposed back to [batch, num_heads, seq_len, head_dim]
            key_states = cache_layer.keys.transpose(1, 2)
            value_states = cache_layer.values.transpose(1, 2)

        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,  # diff with Llama
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class model_attn(nn.Module):
    def __init__(self, model_id: str, config: AutoConfig):
        super().__init__()
        self.model_id = model_id
        self.config = config

        self.attn = Qwen3MoeAttention(self.config, 0)
        self.trace_attn = None

    def forward(self, hidden_states: torch.Tensor,
                position_embeddings: tuple[torch.Tensor, torch.Tensor],
                attention_mask: Optional[torch.Tensor],
                position_ids: Optional[torch.LongTensor],
                past_key_values: Optional[Cache],
                cache_position: Optional[torch.LongTensor],
                **kwargs: Unpack[FlashAttentionKwargs]
                ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.trace_attn is not None:
            tic = time.perf_counter()
            out = self.trace_attn(hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kwargs)
            toc = time.perf_counter()
            print_rank0("Trace attn time: ", toc - tic, " seconds")
        else:
            tic = time.perf_counter()
            out = self.attn(hidden_states, position_embeddings, attention_mask, past_key_values, cache_position, **kwargs)
            toc = time.perf_counter()
            print_rank0("Attn time: ", toc - tic, " seconds")
        return out


def clear_cache():
    return torch.sum(torch.randn(10000, 1000, dtype=torch.bfloat16))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Benchmark vanilla attention module')
    parser.add_argument('--model_id', type=str, default="Qwen/Qwen3-30B-A3B", 
                        help='Model ID to use for benchmarking')
    parser.add_argument('--batch_size', type=int, default=1, 
                        help='Batch size for input tensors')
    parser.add_argument('--local_rank', type=int, default=0, 
                        help='Local rank for distributed inference')
    parser.add_argument('--cache_length', type=int, default=1024, 
                        help='Cache length for attention (sequence length for decoding)')
    parser.add_argument('--seq_length', type=int, default=1, 
                        help='Current sequence length (1 for decoding, longer for prefill)')
    parser.add_argument('--max_cache_len', type=int, default=4096, 
                        help='Max cache length for attention')
    
    args = parser.parse_args()
    
    print_rank0("Using vanilla attention implementation")
    
    model_id = args.model_id
    batch_size = args.batch_size
    cache_length = args.cache_length
    seq_length = args.seq_length
    max_cache_len = args.max_cache_len

    config = AutoConfig.from_pretrained(
        model_id,
        torchscript=False,
        trust_remote_code=True,
    )

    config.batch_size = batch_size
    config.max_cache_len = max_cache_len
    rotary_emb = Qwen3MoeRotaryEmbedding(config=config)
    
    print_rank0(f"Cache length: {cache_length}, Sequence length: {seq_length}")

    models = []

    NUM_MODELS = 1
    NUM_ITERATIONS = 100
    
    for i in range(NUM_MODELS):
        model = model_attn(model_id, config)

        model.to("cpu")
        model.eval()
        
        # Initialize weights to proper dtype
        model.attn.initialize_weights()

        models.append(model)

        model.trace_attn = None

    torch.manual_seed(0)

    # Create input tensors without gradients for inference
    with torch.no_grad():
        # For decoding: current sequence length is seq_length, but we need position info for cache_length
        hidden_states = torch.randn(batch_size, seq_length, config.hidden_size, dtype=torch.bfloat16, requires_grad=False).to("cpu")
        
        # For decoding, position_ids should represent the current position in the sequence
        # Let's assume we're at position cache_length-1 (end of cache) for decoding
        current_position = cache_length - 1
        position_ids = torch.arange(current_position, current_position + seq_length, dtype=torch.long, requires_grad=False).unsqueeze(0).to("cpu")
        # cache_position should only contain positions for the current sequence being added
        cache_position = torch.arange(current_position, current_position + seq_length, dtype=torch.long, requires_grad=False).to("cpu")
        
        position_embeddings = rotary_emb(hidden_states, position_ids)
        
        # For decoding attention mask: we can attend to all previous positions + current position
        # Create position tensor that represents current positions
        current_positions = torch.arange(current_position, current_position + seq_length, dtype=torch.long, requires_grad=False).unsqueeze(0).to("cpu")
        attention_mask = build_cache_mask_4d(current_positions, cache_length)

    past_key_values = StaticCache(config=config, batch_size=batch_size, max_cache_len=max_cache_len, dtype=torch.bfloat16)

    print(f"number of layers in past_key_values: {len(past_key_values.layers)}")
    print(f"shape of key_cache for first layer : {past_key_values.layers[0].keys.shape}")
    # exit(0)

    # Run benchmarking iterations with no gradient computation
    with torch.no_grad():
        for i in range(NUM_ITERATIONS):
            out = models[i%NUM_MODELS](hidden_states, position_embeddings, attention_mask, position_ids, past_key_values, cache_position)
            # clear_cache()
    
    print_rank0("Output: ", out[0], out[1])