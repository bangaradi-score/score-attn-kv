import torch
from torch import nn
from typing import Tuple, Optional


def make_inputs(batch_size: int, seq_length: int, hidden_size: int, 
                cache_length: int, device: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> dict:
    """
    Create common input tensors for both attention implementations.
    
    Args:
        batch_size: Batch size
        seq_length: Current sequence length (1 for decoding)
        hidden_size: Hidden dimension size
        cache_length: Total cache/context length
        device: Device to place tensors on
        dtype: Data type for tensors
    
    Returns:
        Dictionary containing all input tensors
    """
    torch.manual_seed(42)  # Fixed seed for reproducibility
    
    # Hidden states for current position(s)
    hidden_states = torch.randn(batch_size, seq_length, hidden_size, 
                                dtype=dtype, requires_grad=False).to(device)
    
    # Residual connection (for score attention)
    residual = torch.randn(batch_size, seq_length, hidden_size, 
                          dtype=dtype, requires_grad=False).to(device)
    
    # Position IDs for current token(s)
    current_position = cache_length - seq_length
    position_ids = torch.arange(current_position, current_position + seq_length, 
                                dtype=torch.long, requires_grad=False).unsqueeze(0).to(device)
    
    # Cache position for all positions up to current
    cache_position = torch.arange(0, cache_length, dtype=torch.long, 
                                  requires_grad=False).to(device)
    
    # Current positions for mask creation
    current_positions = torch.arange(current_position, current_position + seq_length, 
                                     dtype=torch.long, requires_grad=False).unsqueeze(0).to(device)
    
    return {
        "hidden_states": hidden_states,
        "residual": residual,
        "position_ids": position_ids,
        "cache_position": cache_position,
        "current_positions": current_positions,
        "current_position": current_position,
        "seq_length": seq_length,
        "cache_length": cache_length
    }


def initialize_weights_for_models(vanilla_model, score_model, config):
    """
    Initialize weights identically for both vanilla and score attention models.
    
    Args:
        vanilla_model: Vanilla attention model instance
        score_model: Score attention model instance
        config: Model configuration
    """
    torch.manual_seed(42)  # Fixed seed for reproducibility
    
    # Generate identical weights
    q_weight = torch.randn(config.num_attention_heads * config.head_dim, 
                           config.hidden_size, dtype=torch.bfloat16)
    k_weight = torch.randn(config.num_key_value_heads * config.head_dim, 
                           config.hidden_size, dtype=torch.bfloat16)
    v_weight = torch.randn(config.num_key_value_heads * config.head_dim, 
                           config.hidden_size, dtype=torch.bfloat16)
    o_weight = torch.randn(config.hidden_size, 
                           config.num_attention_heads * config.head_dim, dtype=torch.bfloat16)
    
    # Initialize vanilla attention weights
    with torch.no_grad():
        vanilla_model.attn.q_proj.weight.data = q_weight.clone()
        vanilla_model.attn.k_proj.weight.data = k_weight.clone()
        vanilla_model.attn.v_proj.weight.data = v_weight.clone()
        vanilla_model.attn.o_proj.weight.data = o_weight.clone()
        
        # Set biases to None or zero if they exist
        if vanilla_model.attn.q_proj.bias is not None:
            vanilla_model.attn.q_proj.bias.data.zero_()
        if vanilla_model.attn.k_proj.bias is not None:
            vanilla_model.attn.k_proj.bias.data.zero_()
        if vanilla_model.attn.v_proj.bias is not None:
            vanilla_model.attn.v_proj.bias.data.zero_()
        if vanilla_model.attn.o_proj.bias is not None:
            vanilla_model.attn.o_proj.bias.data.zero_()
    
    # Initialize score attention weights (it will use prepack_qkv)
    with torch.no_grad():
        score_model.attn.q_proj.weight = nn.Parameter(q_weight.clone())
        score_model.attn.k_proj.weight = nn.Parameter(k_weight.clone())
        score_model.attn.v_proj.weight = nn.Parameter(v_weight.clone())
        score_model.attn.o_proj.weight = nn.Parameter(o_weight.clone())
        
        # Now prepack the weights for score attention
        score_model.attn.prepack_qkv()


def create_vanilla_kv_cache(batch_size: int, num_heads: int, max_length: int, 
                           head_dim: int, num_layers: int = 1,
                           device: str = "cpu", dtype: torch.dtype = torch.bfloat16) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create KV cache for vanilla attention.
    
    Returns:
        Tuple of (key_cache, value_cache) tensors
    """
    # Initialize with zeros (empty cache)
    key_cache = torch.zeros(batch_size, num_heads, max_length, head_dim, 
                           dtype=dtype, device=device)
    value_cache = torch.zeros(batch_size, num_heads, max_length, head_dim, 
                             dtype=dtype, device=device)
    return key_cache, value_cache


def convert_vanilla_to_score_kv_cache(vanilla_key_cache: torch.Tensor, 
                                      vanilla_value_cache: torch.Tensor,
                                      num_layers: int,
                                      num_key_value_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert vanilla KV cache format to score attention format.
    
    Vanilla format: (batch, num_heads, seq_len, head_dim)
    Score format: (num_layers, num_key_value_heads, batch, max_cache_len, head_dim)
    
    Args:
        vanilla_key_cache: Key cache from vanilla attention
        vanilla_value_cache: Value cache from vanilla attention
        num_layers: Number of transformer layers
        num_key_value_heads: Number of KV heads (for GQA/MQA)
    
    Returns:
        Tuple of (key_cache, value_cache) in score attention format
    """
    batch_size, num_heads, seq_len, head_dim = vanilla_key_cache.shape
    
    # For score attention, we need to reshape considering GQA/MQA
    # If using GQA, we need to group heads appropriately
    if num_heads != num_key_value_heads:
        # Group query heads that share KV heads
        group_size = num_heads // num_key_value_heads
        
        # Reshape to group heads: (batch, num_kv_heads, group_size, seq_len, head_dim)
        key_reshaped = vanilla_key_cache.view(batch_size, num_key_value_heads, group_size, seq_len, head_dim)
        value_reshaped = vanilla_value_cache.view(batch_size, num_key_value_heads, group_size, seq_len, head_dim)
        
        # Take first head from each group (they should be identical in GQA)
        key_cache = key_reshaped[:, :, 0, :, :]  # (batch, num_kv_heads, seq_len, head_dim)
        value_cache = value_reshaped[:, :, 0, :, :]
    else:
        key_cache = vanilla_key_cache
        value_cache = vanilla_value_cache
    
    # Transpose to score format: (num_kv_heads, batch, seq_len, head_dim)
    key_cache = key_cache.transpose(0, 1)  # (num_kv_heads, batch, seq_len, head_dim)
    value_cache = value_cache.transpose(0, 1)
    
    # Add layer dimension: (num_layers, num_kv_heads, batch, seq_len, head_dim)
    key_cache = key_cache.unsqueeze(0).expand(num_layers, -1, -1, -1, -1)
    value_cache = value_cache.unsqueeze(0).expand(num_layers, -1, -1, -1, -1)
    
    return key_cache, value_cache


def initialize_kv_caches(config, batch_size: int = 1, device: str = "cpu") -> dict:
    """
    Initialize KV caches for both vanilla and score attention.
    
    Args:
        config: Model configuration
        batch_size: Batch size
        device: Device to place tensors on
    
    Returns:
        Dictionary with vanilla and score KV caches
    """
    # Create vanilla KV cache
    vanilla_key, vanilla_value = create_vanilla_kv_cache(
        batch_size=batch_size,
        num_heads=config.num_attention_heads,
        max_length=config.max_cache_len,
        head_dim=config.head_dim,
        device=device,
        dtype=torch.bfloat16
    )
    
    # Convert to score attention format
    score_key, score_value = convert_vanilla_to_score_kv_cache(
        vanilla_key, vanilla_value,
        num_layers=config.num_hidden_layers,
        num_key_value_heads=config.num_key_value_heads
    )
    
    return {
        "vanilla": (vanilla_key, vanilla_value),
        "score": (score_key, score_value)
    }

def build_cache_mask_3d(cache_positions: torch.Tensor, max_cache_len: int) -> torch.Tensor:
    """
    Build 3D cache mask for score attention.
    cache_positions: (B, S) long/int
    Returns: (B, S, K) bf16 with {0, -inf}, where K = max_cache_len (static)
    """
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

def build_cache_mask_4d(cache_positions: torch.Tensor, max_cache_len: int) -> torch.Tensor:
    """
    Build 4D cache mask for vanilla attention.
    cache_positions: (B, S) long/int
    Returns: (B, 1, S, K) bf16 with {0, -inf}, where K = max_cache_len (static)
    """
    # First create 3D mask
    mask_3d = build_cache_mask_3d(cache_positions, max_cache_len)
    # Add head dimension for broadcasting across attention heads
    return mask_3d.unsqueeze(1)  # (B, 1, S, K)

def convert_mask_3d_to_4d(mask_3d: torch.Tensor) -> torch.Tensor:
    """
    Convert 3D mask (used by score attention) to 4D mask (used by vanilla attention).
    Args:
        mask_3d: (B, S, K) tensor
    Returns:
        mask_4d: (B, 1, S, K) tensor
    """
    return mask_3d.unsqueeze(1)

def convert_mask_4d_to_3d(mask_4d: torch.Tensor) -> torch.Tensor:
    """
    Convert 4D mask (used by vanilla attention) to 3D mask (used by score attention).
    Args:
        mask_4d: (B, 1, S, K) or (B, H, S, K) tensor
    Returns:
        mask_3d: (B, S, K) tensor
    """
    if mask_4d.dim() == 4:
        return mask_4d[:, 0, :, :]  # Take first head dimension
    else:
        raise ValueError(f"Expected 4D tensor, got {mask_4d.dim()}D tensor")