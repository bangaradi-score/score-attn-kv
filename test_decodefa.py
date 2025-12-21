"""
Independent test of mxfp4 MoE kernel implementation.

This test:
1. Initializes weights in bf16 format
2. Converts them to mxfp4 format for quantized MoE calculations
3. Implements a naive bf16 MoE for comparison
4. Compares outputs between mxfp4 and bf16 implementations
"""

import os
import torch
import argparse
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Tuple, Dict

import time

from score_engine import score_nn_cpu

# BS = 1
# S = 10
# S_cache = 2_000

# max_cache_length = S_cache + 1_000

DecoderLayers = 1

HD = 128
HS = 2048

NQH = 32
NKVH = 4

GS = NQH // NKVH

def create_attention_mask(BS, NQH, S, max_cache_length):
    # Create the base attention mask tensor
    attention_mask = torch.zeros(BS, NQH, S, max_cache_length, dtype=torch.bfloat16)
    
    # For causal attention during decoding, we need to mask future positions
    # Create a causal mask that prevents attending to future tokens
    # The mask should have shape [S, max_cache_length] to be broadcastable
    causal_mask = torch.triu(torch.ones(S, max_cache_length), diagonal=max_cache_length - S + 1).bool()
    
    # Apply the causal mask by setting masked positions to -inf
    # attention_mask.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), -torch.inf)
    attention_mask.masked_fill_(causal_mask.unsqueeze(0).unsqueeze(0), -torch.inf)
    
    # Optional debug prints (can be removed in production)
    print("attention Mask shape:", attention_mask.shape)
    print("causal_mask shape:", causal_mask.shape)
    # print("attention Mask sample:")
    print(attention_mask[0, 0, :, :])  # Print first batch, first head for inspection
    print(attention_mask[0, 1, :, :])  # Print first batch, first head for inspection
    print(attention_mask[0, 2, :, :])  # Print first batch, first head for inspection

    return attention_mask

def initialize_bf16_weights():
    """Initialize FA weights in bf16 format"""
    scale = 5 * 1e-1
    key_cache = None
    values_cache = None
    
    key_cache = torch.empty(DecoderLayers, NKVH, BS, max_cache_length, HD, dtype=torch.bfloat16)
    values_cache = torch.empty(DecoderLayers, NKVH, BS, max_cache_length, HD, dtype=torch.bfloat16)
    if S_cache != 0:
        keys_prev = torch.randn(DecoderLayers, NKVH, BS, S_cache, HD, dtype=torch.bfloat16)
        values_prev = torch.randn(DecoderLayers, NKVH, BS, S_cache, HD, dtype=torch.bfloat16)
        key_cache[:, :, :, :S_cache, :] = keys_prev
        values_cache[:, :, :, :S_cache, :] = values_prev
    pos = torch.arange(S_cache, S_cache + S, dtype=torch.long)
    print(pos.shape)
    cache_position = pos.unsqueeze(0).expand(BS, -1)  # Shape: (BS, S)

    print(key_cache.shape)
    print(values_cache.shape)
    print(cache_position.shape)

    attention_mask = create_attention_mask(BS, NQH, S, S_cache + S)
    seq_info = torch.tensor(S_cache, dtype=torch.long)
    # exit(0)

    weights = {
        "ip" : torch.randn(BS, S, HS, dtype=torch.bfloat16) * scale,
        "Q_wei" : torch.randn(NQH * HD, HS, dtype=torch.bfloat16) * scale,
        "K_wei" : torch.randn(NKVH * HD, HS, dtype=torch.bfloat16) * scale,
        "V_wei" : torch.randn(NKVH * HD, HS, dtype=torch.bfloat16) * scale,
        "q_rmsnorm_wei" : torch.randn(HD, dtype=torch.bfloat16) * scale,
        "k_rmsnorm_wei" : torch.randn(HD, dtype=torch.bfloat16) * scale,
        "q_rmsnorm_epsilon" : 1e-6,
        "k_rmsnorm_epsilon" : 1e-6,
        "rope_theta" : 1000000.0,
        "key_cache" : key_cache,
        "values_cache" : values_cache,
        "key_cache_reference" : key_cache.clone(),
        "values_cache_reference" : values_cache.clone(),
        "position_ids" : cache_position,
        "cache_position" : S_cache,
        "seq_info" : seq_info,
        "attention_mask" : attention_mask,
    }
    return weights

def preprocess_weights_for_ref(weights):
    QKV_wei = torch.cat([weights['Q_wei'], weights['K_wei'], weights['V_wei']], dim=0)
    weights['ref_QKV_wei'] = QKV_wei.t().contiguous()
    return weights

def prepack_matrix(b, M, N, K):
    # b is of shape [K, N] for GEMM where A is [M, K] and B is [K, N]
    K_half = (((K-1)//2)+1)
    pad = K_half * 2 - K
    K_half = int(K_half)
    pad = int(pad)
    b = torch.nn.functional.pad(b, (0, 0, 0, pad), value=0)
    b = torch.reshape(b, [K_half, 2, N]) # []
    b = torch.permute(b, [0, 2, 1])
    b = torch.reshape(b, [K_half, 2 * N])
    K_half_16 = ((((((K-1)//2)+1)-1)//16)+1)*16
    pad = K_half_16 - K_half
    K_half = int(K_half)
    pad = int(pad)
    b = torch.nn.functional.pad(b, (0, 0, 0, pad), value=0)
    B_cols = ((2*N-1)//32 + 1) * 32
    pad_right = B_cols - 2*N
    b = torch.nn.functional.pad(b, (0, pad_right, 0, 0), value=0)
    num_tiles_x = B_cols//32
    num_tiles_y = K_half_16//16
    b = torch.reshape(b, [-1,16, num_tiles_x ,32])
    b = torch.permute(b, [0, 2, 1, 3])
    b = torch.reshape(b, [num_tiles_y*num_tiles_x, 16*32])
    return b

def preprocess_weights_for_score(weights):
    GS = NQH // NKVH # 8

    # Concatenate Q, K, and V weights before reshaping
    QKV_wei = torch.cat([weights['Q_wei'], weights['K_wei'], weights['V_wei']], dim=0)
    
    # Reshape the concatenated weights for grouped processing
    Q_wei = QKV_wei[:NQH*HD, :].view(NKVH, GS * HD, HS)
    K_wei = QKV_wei[NQH*HD:NQH*HD+NKVH*HD, :].view(NKVH, HD, HS)
    V_wei = QKV_wei[NQH*HD+NKVH*HD:, :].view(NKVH, HD, HS)

    QKV_wei_stacked = torch.cat([Q_wei, K_wei, V_wei], dim=1)

    prepacked_QKV_wei = torch.stack([
        prepack_matrix(QKV_wei_stacked[i].t().contiguous(), 0, (GS + 2) * HD, HS) for i in range(NKVH)
    ])

    weights['score_QKV_wei'] = prepacked_QKV_wei.contiguous()
    return weights

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(q, k , sin, cos, unsqueeze_dim):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)

def eager_attention_forward(q, key_cache, values_cache, attention_mask, layer_idx=0):
    n_groups = NQH // NKVH
    scaling = HD ** -0.5

    q_transposed = q.reshape(-1, S, NQH, HD).transpose(1, 2)
    layer_key_cache = key_cache[layer_idx].transpose(0, 1)
    layer_values_cache = values_cache[layer_idx].transpose(0, 1)
    # print("q shape : ", q.shape)
    # print("q_transposed shape : ", q_transposed.shape)
    # print("key_cache shape : ", layer_key_cache.shape)
    # print("values_cache shape : ", layer_values_cache.shape)
    
    key_states = repeat_kv(layer_key_cache, n_groups)
    value_states = repeat_kv(layer_values_cache, n_groups)
    # print("key_states shape : ", key_states.shape)
    # print("value_states shape : ", value_states.shape)
    
    attn_weights = torch.matmul(q_transposed, key_states.transpose(2, 3)) * scaling
    # print("attn_weights shape : ", attn_weights.shape)
    attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    # attn_weights = attn_weights.to(torch.bfloat16)
    # # TODO : dropout can be added later

    
    print("attn_weights shape : ", attn_weights.shape)
    print("value_states shape : ", value_states.shape)
    attn_output = torch.matmul(attn_weights, value_states) # (BS, NQH, S, HD)
    print("attn_output shape : ", attn_output.shape)
    attn_output = attn_output.transpose(1, 2).contiguous() # (BS, S, NQH, HD)
    # print("attn_output : ", attn_output.shape)
    # attn_output = attn_weights
    return attn_weights, attn_output

def ref_decodefa(ip, QKV_wei, q_rmsnorm_wei, k_rmsnorm_wei, q_rmsnorm_epsilon, k_rmsnorm_epsilon, key_cache, values_cache, position_ids, sin, cos, attention_mask,layer_idx=0):
    out = torch.matmul(ip, QKV_wei)
    
    # De-concatenate Q, K, V from the output
    q = out[:, :, :NQH*HD]
    k = out[:, :, NQH*HD : NQH*HD + NKVH*HD]
    v = out[:, :, NQH*HD + NKVH*HD : NQH*HD + NKVH*HD + NKVH*HD]

    q_shape = q.shape
    k_shape = k.shape
    v_shape = v.shape

    q_out = q.reshape(-1, S, HD)
    k_out = k.reshape(-1, S, HD)

    # RMSNorm for Q
    q_variance = q_out.to(torch.float32).pow(2).mean(-1, keepdim=True)
    q_out = q_out * torch.rsqrt(q_variance + q_rmsnorm_epsilon)
    q_out = (q_out * q_rmsnorm_wei.unsqueeze(0)).to(ip.dtype)
    
    # RMSNorm for K
    k_variance = k_out.to(torch.float32).pow(2).mean(-1, keepdim=True)
    k_out = k_out * torch.rsqrt(k_variance + k_rmsnorm_epsilon)
    k_out = (k_rmsnorm_wei.unsqueeze(0) * k_out).to(ip.dtype)

    q = q_out.reshape(q_shape)
    k = k_out.reshape(k_shape)

    q_shape = q.shape
    k_shape = k.shape
    
    q_embed, k_embed = apply_rope(q.reshape(BS, S, NQH, HD), k.reshape(BS, S, NKVH, HD), sin, cos, unsqueeze_dim=2)

    q = q_embed.reshape(q_shape)
    k = k_embed.reshape(k_shape)

    # Reshape k and v to match cache format: (BS, S, NKVH, HD)
    k_for_cache = k.reshape(BS, S, NKVH, HD).permute(2, 0, 1, 3)  # (NKVH, BS, S, HD)
    v_for_cache = v.reshape(BS, S, NKVH, HD).permute(2, 0, 1, 3)  # (NKVH, BS, S, HD)
    
    # Use position_ids to determine where to store in the cache
    # position_ids shape: (BS, S) - contains the actual positions for each token
    # Cache shape: (DecoderLayers, BS, NKVH, S_cache + S, HD)

    # print("position ids : ", position_ids)
    # print("k_for_cache : ", k_for_cache)
    # print("v_for_cache : ", v_for_cache)

    # exit(0)

    # Store keys and values at the positions specified by position_ids
    for batch_idx in range(BS):
        for seq_idx in range(S):
            pos = position_ids[batch_idx, seq_idx].item()
            # print("previous values of k v cache : ", key_cache[layer_idx, :, batch_idx, pos, :], values_cache[layer_idx, :, batch_idx, pos, :])
            key_cache[layer_idx, :, batch_idx, pos, :] = k_for_cache[:, batch_idx, seq_idx, :]
            values_cache[layer_idx, :, batch_idx, pos, :] = v_for_cache[:, batch_idx, seq_idx, :]
            # print("after values of k v cache : ", key_cache[layer_idx, :, batch_idx, pos, :], values_cache[layer_idx, :, batch_idx, pos, :])
            # exit(0)
    
    # print("key_cache shape : ", key_cache.shape)
    # print("values_cache shape : ", values_cache.shape)
    # print("key cache part shape : ", key_cache[:, :, :, :S_cache+S, :].shape)
    # print("values_cache part shape : ", values_cache[:, :, :, :S_cache+S, :].shape)
    # exit(0)
    
    # eager attention forward function
    attn_weights, attn_output = eager_attention_forward(q, key_cache[:, :, :, :S_cache+S, :], values_cache[:, :, :, :S_cache+S, :], attention_mask)
    # print("attn_weights shape : ", attn_weights.shape)

    # Re-concatenate the processed Q, K with original V
    final_output = torch.cat([q, k, v], dim=2)
    
    return final_output, attn_weights, attn_output

def clear_cache():
    return torch.sum(torch.randn(10000, 1000, dtype=torch.bfloat16))

# Print specific mismatched indices
def print_mismatched_indices(output, ref_output, name, max_print=5):
    # Use torch.isclose (element-wise version of torch.allclose)
    mismatch_mask = ~torch.isclose(output, ref_output, rtol=1e-2, atol=1e-2)
    if mismatch_mask.any():
        print(f"\n{name} mismatches:")
        mismatch_indices = torch.nonzero(mismatch_mask, as_tuple=False)
        num_to_print = min(max_print, len(mismatch_indices))
        for i in range(num_to_print):
            idx = tuple(mismatch_indices[i].tolist())
            output_val = output[idx].item()
            ref_val = ref_output[idx].item()
            diff_val = output[idx].item() - ref_output[idx].item()
            print(f"  Index {idx}: output={output_val:.6f}, ref={ref_val:.6f}, diff={diff_val:.6f}")
        if len(mismatch_indices) > max_print:
            print(f"  ... and {len(mismatch_indices) - max_print} more mismatches")
    else:
        print(f"\n{name}: All values match within tolerance")

def compare_outputs(buffer, ref_output, BS, S, HD, NQH, NKVH, GS):
    """
    Compare the actual output from the kernel with the reference output.
    
    Args:
        buffer: The output buffer from the kernel
        ref_output: The reference output from the naive implementation
        BS: Batch size
        HD: Hidden dimension
        NQH: Number of query heads
        NKVH: Number of key/value heads
        GS: Group size (NQH // NKVH)
    """
    # Extract and reshape the output from the buffer
    output = buffer[:NKVH * BS * S * (GS + 2) * HD]
    output = output.reshape(NKVH, BS, S, (GS + 2) * HD)

    # De-interleave the Q, K, and V slices from the grouped output
    q_slices = output[:, :, :, :GS * HD]
    k_slices = output[:, :, :, GS * HD:(GS + 1) * HD]
    v_slices = output[:, :, :, (GS + 1) * HD:]

    q_output = q_slices.permute(1, 2, 0, 3).reshape(BS, S, NKVH * GS * HD)
    k_output = k_slices.permute(1, 2, 0, 3).reshape(BS, S, NKVH * HD)
    v_output = v_slices.permute(1, 2, 0, 3).reshape(BS, S, NKVH * HD)
    ref_q_output = ref_output[:, :, :NQH*HD]
    ref_k_output = ref_output[:, :, NQH*HD : NQH*HD + NKVH*HD]
    ref_v_output = ref_output[:, :, NQH*HD + NKVH*HD : NQH*HD + NKVH*HD + NKVH*HD]

    # Compare all the outputs
    # Q output comparison
    q_diff = torch.abs(q_output - ref_q_output)
    q_avg_error = torch.mean(q_diff).item()
    q_rel_error = torch.mean(q_diff / (torch.abs(ref_q_output) + 1e-8)).item()
    print(f"Q output - Average error: {q_avg_error:.6f}, Relative error: {q_rel_error:.6f}")
    print(f"Q output - First 5 values (actual): {q_output.flatten()[:5]}")
    print(f"Q output - First 5 values (ref): {ref_q_output.flatten()[:5]}")
    print(f"q_output == ref_q_output: {torch.allclose(q_output, ref_q_output, rtol=1e-2, atol=1e-2)}")
    
    # K output comparison
    k_diff = torch.abs(k_output - ref_k_output)
    k_avg_error = torch.mean(k_diff).item()
    k_rel_error = torch.mean(k_diff / (torch.abs(ref_k_output) + 1e-8)).item()
    print(f"K output - Average error: {k_avg_error:.6f}, Relative error: {k_rel_error:.6f}")
    print(f"K output - First 5 values (actual): {k_output.flatten()[:5]}")
    print(f"K output - First 5 values (ref): {ref_k_output.flatten()[:5]}")
    print(f"k_output == ref_k_output: {torch.allclose(k_output, ref_k_output, rtol=1e-2, atol=1e-2)}")
    
    # V output comparison
    v_diff = torch.abs(v_output - ref_v_output)
    v_avg_error = torch.mean(v_diff).item()
    v_rel_error = torch.mean(v_diff / (torch.abs(ref_v_output) + 1e-8)).item()
    print(f"V output - Average error: {v_avg_error:.6f}, Relative error: {v_rel_error:.6f}")
    print(f"V output - First 5 values (actual): {v_output.flatten()[:5]}")
    print(f"V output - First 5 values (ref): {ref_v_output.flatten()[:5]}")
    print(f"v_output == ref_v_output: {torch.allclose(v_output, ref_v_output, rtol=1e-2, atol=1e-2)}")
    
    print_mismatched_indices(q_output, ref_q_output, "Q output")
    print_mismatched_indices(k_output, ref_k_output, "K output")
    print_mismatched_indices(v_output, ref_v_output, "V output")

# default rope function, there are other variants possible as well.
# def _compute_default_rope_parameters(
def _rope_init(
    rope_theta,
    partial_rotary_factor,
    head_dim
) -> tuple["torch.Tensor", float]:

    base = rope_theta
    partial_rotary_factor = partial_rotary_factor if partial_rotary_factor else 1.0
    head_dim = head_dim
    dim = int(head_dim * partial_rotary_factor)

    attention_factor = 1.0  # Unused in this type of RoPE

    # Compute the inverse frequencies
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
    return inv_freq, attention_factor

def qwen3_rotary_embeddings(x, position_ids, inv_freq, attention_scaling):
    inv_freq_expanded = inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
    position_ids_expanded = position_ids[:, None, :].float()

    device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):  # Force float32
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * attention_scaling
        sin = emb.sin() * attention_scaling

    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def compare_kv_cache(key_cache_reference, values_cache_reference, key_cache, values_cache):
    key_diff = torch.mean(torch.abs(key_cache[:, :, :, :S_cache+S, :] - key_cache_reference[:, :, :, :S_cache+S, :]))
    values_diff = torch.mean(torch.abs(values_cache[:, :, :, :S_cache+S, :] - values_cache_reference[:, :, :, :S_cache+S, :]))
    print(f"Key cache diff: {key_diff}")
    print(f"Values cache diff: {values_diff}")

    print_mismatched_indices(key_cache[:, :, :, :S_cache+S, :], key_cache_reference[:, :, :, :S_cache+S, :], "Key cache")
    print_mismatched_indices(values_cache[:, :, :, :S_cache+S, :], values_cache_reference[:, :, :, :S_cache+S, :], "Values cache")

def compare_attn_weights(ref_attn_weights, buffer, BS, S_cache, S, max_cache_length, HD, NQH, NKVH, GS):
    # qkv_offset = NKVH * BS * S * (GS + 2) * HD
    qkv_offset = NKVH * BS * max_cache_length * (GS+2) * HD
    attn_weights_size = NKVH * BS * S * GS * (S_cache + S)
    attn_weights = buffer[qkv_offset : qkv_offset + attn_weights_size]

    # print("is attn_weights zero : ", torch.allclose(attn_weights, torch.zeros_like(attn_weights), atol=1e-1))
    # exit(0)
    
    # The layout from C++ is (NKVH, BS, S, GS, max_cache_length)
    # We need to bring it to the reference shape of (BS, NQH, S, max_cache_length)
    attn_weights = attn_weights.reshape(NKVH, BS, S, GS, S_cache + S)
    
    # Permute to (BS, NKVH, GS, S, max_cache_length) and make contiguous
    attn_weights = attn_weights.permute(1, 0, 3, 2, 4).contiguous()
    
    # Reshape to (BS, NQH, S, max_cache_length)
    attn_weights = attn_weights.reshape(BS, NQH, S, S_cache + S)

    print(f"attn_weights shape : {attn_weights.shape}")
    print(ref_attn_weights.shape)
    # exit(0)

    print(f"Attn_Weights (ref) == Attn_Weights (score): {torch.allclose(attn_weights, ref_attn_weights, rtol=1e-2, atol=1e-2)}")
    rtol = 1e-2
    atol = 1e-2
    tolerance = atol + rtol * torch.abs(ref_attn_weights)
    attn_weights_rel_error = torch.mean(torch.abs(attn_weights - ref_attn_weights) / tolerance).item()
    print(f"Attn weights relative error: {attn_weights_rel_error}")

    attn_weights_diff = torch.mean(torch.abs(attn_weights - ref_attn_weights))
    print(f"Attn weights diff (ref - score): {attn_weights_diff}")
    print_mismatched_indices(attn_weights, ref_attn_weights, "Attn weights")

# def compare_attn_output(ref_attn_output, buffer, BS, S_cache, S, HD, NQH, NKVH, GS):
#     pass

def compare_attn_outputs(buffer, ref_output, BS, S, HD, NQH, NKVH, GS):
    """
    Compare the actual output from the kernel with the reference output.
    
    Args:
        buffer: The output buffer from the kernel
        ref_output: The reference output from the naive implementation
        BS: Batch size
        HD: Hidden dimension
        NQH: Number of query heads
        NKVH: Number of key/value heads
        GS: Group size (NQH // NKVH)
    """
    print(f"ref_output shape : {ref_output.shape}")
    # Extract and reshape the output from the buffer
    # output = buffer[:NKVH * BS * S * (GS + 2) * HD]
    # output = output.reshape(NKVH, BS, S, (GS + 2) * HD)

    # # De-interleave the Q, K, and V slices from the grouped output
    # out_slices = output[:, :, :, :GS * HD]
    # out_slices = out_slices.reshape(NKVH, BS, S, GS, HD).permute(1, 2, 0, 3, 4).contiguous()
    # out_slices = out_slices.reshape(BS, S, NQH, HD).contiguous()
    out_slices = buffer
    print(f"out_slices shape : {out_slices.shape}")


    # Compare all the outputs
    # Q output comparison
    q_diff = torch.abs(out_slices - ref_output)
    q_avg_error = torch.mean(q_diff).item()
    
    # Calculate relative error using torch.allclose parameters (rtol=1e-2, atol=1e-2)
    rtol = 1e-2
    atol = 1e-2
    tolerance = atol + rtol * torch.abs(ref_output)
    q_rel_error = torch.mean(q_diff / tolerance).item()
    
    print(f"Final Output - Average error: {q_avg_error:.6f}, Relative error (vs allclose tolerance): {q_rel_error:.6f}")
    print(f"Final Output - First 10 values (actual): {out_slices.flatten()[:25]}")
    print(f"Final Output - First 10 values (ref): {ref_output.flatten()[:25]}")
    print(f"Final Output == ref_output: {torch.allclose(out_slices, ref_output, rtol=1e-2, atol=1e-2)}")
    
    print("out_slices shape : ", out_slices.shape)
    print("ref_output shape : ", ref_output.shape)
    print_mismatched_indices(out_slices, ref_output, "Final Output")
    

if __name__ == "__main__":
    # Set random seeds for reproducibility

    # get arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--bs", type=int, default=1)
    parser.add_argument("--s", type=int, default=2_000)
    parser.add_argument("--s_cache", type=int, default=2_000)

    global S
    global BS
    global S_cache
    global max_cache_length

    args = parser.parse_args()
    S_cache = args.s_cache
    BS = args.bs
    S = args.s
    max_cache_length = S_cache + S + 1000

    seed = 100
    torch.manual_seed(seed)
    np.random.seed(seed)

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
    output_buffer_size = NKVH * BS * max_cache_length * (GS + 2) * HD
    # attn_weights_buffer_size = NKVH * BS * max_cache_length * GS * max_cache_length
    # attn_weights_buffer_size = NKVH * BS * S*10 * GS * max_cache_length
    attn_weights_buffer_size = NKVH * BS * max_cache_length * GS * max_cache_length
    c_fp32_buffer_size = (ldc_fp32_qkv * C_fp32_rows_qkv * int(os.environ['OMP_NUM_THREADS'])) // dtype_w_bf16
    c_fp32_buffer_size = NKVH * BS * GS * HD * int(os.environ['OMP_NUM_THREADS']) * S * 2
    total_buffer_size = output_buffer_size + attn_weights_buffer_size + c_fp32_buffer_size
    # Add some padding to prevent buffer overruns
    total_buffer_size = int(total_buffer_size * 1.2)  # 20% padding
    print(f"total_buffer_size: {total_buffer_size*1.2}")
    print(f"total_buffer_size in GB: {total_buffer_size*1.2 / 1024 / 1024 / 1024}")
    print(f"output_buffer_size in GB: {output_buffer_size / 1024 / 1024 / 1024}")
    print(f"attn_weights_buffer_size in GB: {attn_weights_buffer_size / 1024 / 1024 / 1024}")
    print(f"c_fp32_buffer_size in GB: {c_fp32_buffer_size / 1024 / 1024 / 1024}")
    buffer = torch.empty(total_buffer_size, dtype=torch.bfloat16, device='cpu')
    buffer_old = torch.empty(total_buffer_size, dtype=torch.bfloat16, device='cpu')

    attention_mask = create_attention_mask(BS, NQH, S, max_cache_length)

    weights = initialize_bf16_weights()

    
    # ref impl
    ref_weights = preprocess_weights_for_ref(weights)

    # rope init
    inv_freq, attention_scaling = _rope_init(weights['rope_theta'], None, HD)
    print(inv_freq.shape)
    print(attention_scaling)

    # call rope_embeddings with hidden_states and position_ids
    # hidden_states : (BS, S, HS)
    # position_ids : (BS, S)
    hidden_states = weights['ip']
    position_ids = weights['position_ids']
    cos, sin = qwen3_rotary_embeddings(hidden_states, position_ids, inv_freq, attention_scaling)

    print(cos.shape)
    print(sin.shape)
    ref_output, ref_attn_weights, ref_attn_output = ref_decodefa(ref_weights['ip'], ref_weights['ref_QKV_wei'], weights['q_rmsnorm_wei'], weights['k_rmsnorm_wei'], weights['q_rmsnorm_epsilon'], weights['k_rmsnorm_epsilon'], weights['key_cache_reference'], weights['values_cache_reference'], position_ids, sin, cos, weights['attention_mask'], layer_idx=0)
    print(ref_attn_weights.shape)
    # exit(0)
    
    tic = time.perf_counter()
    ref_output, ref_attn_weights, ref_attn_output = ref_decodefa(ref_weights['ip'], ref_weights['ref_QKV_wei'], weights['q_rmsnorm_wei'], weights['k_rmsnorm_wei'], weights['q_rmsnorm_epsilon'], weights['k_rmsnorm_epsilon'], weights['key_cache_reference'], weights['values_cache_reference'], position_ids, sin, cos, weights['attention_mask'], layer_idx=0)
    toc = time.perf_counter()
    print(f"Ref decodefa: {toc - tic} seconds")

    # exit(0)

    # score impl
    score_weights = preprocess_weights_for_score(weights)
    qkv_stride0 = score_weights['score_QKV_wei'].stride(0)

    layer_idx = 0
    
    tic = time.perf_counter()
    result = score_nn_cpu.decodefa_qwen3moe_v4_interface(
    # result = score_nn_cpu.decodefa_qwen3moe_nobarrier_interface(
                layer_idx, 
                score_weights['ip'], 
                score_weights['score_QKV_wei'], 
                weights['q_rmsnorm_wei'], 
                weights['k_rmsnorm_wei'], 
                weights['q_rmsnorm_epsilon'], 
                weights['k_rmsnorm_epsilon'], 
                weights['key_cache'], 
                weights['values_cache'], 
                weights['seq_info'], 
                weights['attention_mask'], 
                max_cache_length, 
                sin, cos, 
                BS, 
                # S, 
                HD, HS, NQH, NKVH, 
                buffer
            )
    toc = time.perf_counter()
    print(f"Score decodefa: {toc - tic} seconds")

    weights['seq_info'] = weights['seq_info'] - S
    # clear_cache()
    tic = time.perf_counter()
    result = score_nn_cpu.decodefa_qwen3moe_v4_interface(
                layer_idx, 
                score_weights['ip'], 
                score_weights['score_QKV_wei'], 
                weights['q_rmsnorm_wei'], 
                weights['k_rmsnorm_wei'], 
                weights['q_rmsnorm_epsilon'], 
                weights['k_rmsnorm_epsilon'], 
                weights['key_cache'], 
                weights['values_cache'], 
                weights['seq_info'], 
                weights['attention_mask'], 
                max_cache_length, 
                sin, cos, 
                BS, 
                # S, 
                HD, HS, NQH, NKVH, 
                buffer
            )
    toc = time.perf_counter()
    print(f"Score decodefa: {toc - tic} seconds")

    time_list = []

    for i in range(1):
        ref_output, ref_attn_weights, ref_attn_output = ref_decodefa(score_weights['ip'], ref_weights['ref_QKV_wei'], weights['q_rmsnorm_wei'], weights['k_rmsnorm_wei'], weights['q_rmsnorm_epsilon'], weights['k_rmsnorm_epsilon'], weights['key_cache_reference'], weights['values_cache_reference'], position_ids, sin, cos, weights['attention_mask'], layer_idx=0)
        weights['seq_info'] = weights['seq_info'] - S
        tic = time.perf_counter()
        result = score_nn_cpu.decodefa_qwen3moe_v4_interface(
        # result = score_nn_cpu.decodefa_qwen3moe_nobarrier_interface(
                    layer_idx, 
                    score_weights['ip'], 
                    score_weights['score_QKV_wei'], 
                    weights['q_rmsnorm_wei'], 
                    weights['k_rmsnorm_wei'], 
                    weights['q_rmsnorm_epsilon'], 
                    weights['k_rmsnorm_epsilon'], 
                    weights['key_cache'], 
                    weights['values_cache'], 
                    weights['seq_info'], 
                    weights['attention_mask'], 
                    max_cache_length, 
                    sin, cos, 
                    BS, 
                    # S, 
                    HD, HS, NQH, NKVH, 
                    buffer
                )
        # output = buffer[:NKVH * BS * S * (GS + 2) * HD]
        # output = result.reshape(NKVH, BS, S, (GS) * HD)
        # out_slices = output[:, :, :, :GS * HD]
        # out_slices = out_slices.reshape(NKVH, BS, S, GS, HD).permute(1, 2, 0, 3, 4)
        # out_slices = out_slices.reshape(BS, S, NQH, HD).contiguous() # (BS, S, NKVH, GS, HD)
        # print(out_slices.shape)
        # print(ref_output.shape)
        toc = time.perf_counter()
        # clear_cache()
        time_list.append(toc - tic)
    
    # output = buffer[:NKVH * BS * S * (GS + 2) * HD]
    # output = result.reshape(NKVH, BS, S, (GS) * HD)
    # out_slices = output[:, :, :, :GS * HD]
    # out_slices = out_slices.reshape(NKVH, BS, S, GS, HD).permute(1, 2, 0, 3, 4)
    out_slices = result
    out_slices = out_slices.reshape(BS, S, NQH, HD).contiguous() # (BS, S, NKVH, GS, HD)
    print(f"Average time: {sum(time_list) / len(time_list)} seconds")

    weights['seq_info'] = weights['seq_info'] - S
    # result_old = score_nn_cpu.decodefa_qwen3moe_v4_interface(
    result_old = score_nn_cpu.decodefa_qwen3moe_nobarrier_interface(
                layer_idx, 
                score_weights['ip'], 
                score_weights['score_QKV_wei'], 
                weights['q_rmsnorm_wei'], 
                weights['k_rmsnorm_wei'], 
                weights['q_rmsnorm_epsilon'], 
                weights['k_rmsnorm_epsilon'], 
                weights['key_cache'], 
                weights['values_cache'], 
                weights['seq_info'], 
                weights['attention_mask'], 
                max_cache_length, 
                sin, cos, 
                BS, 
                # S, 
                HD, HS, NQH, NKVH, 
                buffer_old
            )
    
    # output_old = buffer_old[:NKVH * BS * S * (GS + 2) * HD]
    # output_old = result_old.reshape(NKVH, BS, S, (GS) * HD)
    # out_slices_old = output_old[:, :, :, :GS * HD]
    # out_slices_old = out_slices_old.reshape(NKVH, BS, S, GS, HD).permute(1, 2, 0, 3, 4)
    # out_slices_old = out_slices_old.reshape(BS, S, NQH, HD).contiguous() # (BS, S, NKVH, GS, HD)
    out_slices_old = result_old
    out_slices_old = out_slices_old.reshape(BS, S, NQH, HD).contiguous() # (BS, S, NKVH, GS, HD)

    # Compare outputs using the extracted function
    # compare_outputs(buffer, ref_output, BS, S, HD, NQH, NKVH, GS)
    compare_kv_cache(weights['key_cache_reference'], weights['values_cache_reference'], weights['key_cache'], weights['values_cache'])
    compare_attn_weights(ref_attn_weights, buffer, BS, S_cache, S, max_cache_length, HD, NQH, NKVH, GS)
    compare_attn_outputs(out_slices, ref_attn_output, BS, S, HD, NQH, NKVH, GS)
    # compare_attn_outputs(ref_attn_output, buffer, BS, S_cache, S, HD, NQH, NKVH, GS)

    # print(f"average time : {sum(time_list[10:]) / len(time_list[10:])} seconds")


    # ## Comparison between current output and old output
    # print("--------------------------------")
    # print("Comparison between current output and old output")
    # print("--------------------------------")
    # # # compare_outputs(buffer, out_slices_old, BS, S, HD, NQH, NKVH, GS)
    # # compare_kv_cache(weights['key_cache_reference'], weights['values_cache_reference'], weights['key_cache'], weights['values_cache'])
    # # compare_attn_weights(ref_attn_weights, buffer_old, BS, S_cache, S, max_cache_length, HD, NQH, NKVH, GS)
    # compare_attn_outputs(out_slices, out_slices_old, BS, S, HD, NQH, NKVH, GS)
    # compare_attn_outputs(ref_attn_output, out_slices, BS, S, HD, NQH, NKVH, GS)