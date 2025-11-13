#!/usr/bin/env python3
"""
Comprehensive test script to compare Score Attention and Vanilla Attention implementations.
This script ensures both implementations produce identical outputs given the same inputs and weights.
"""

import torch
import numpy as np
from transformers import AutoConfig

# Import both attention implementations
from bench_score_attn import model_attn as ScoreAttentionModel
from bench_score_attn import Qwen3MoeRotaryEmbedding as ScoreRotaryEmbedding
from bench_score_attn import build_cache_mask as build_cache_mask_3d

from bench_qwen_vanilla_attn import model_attn as VanillaAttentionModel
from bench_qwen_vanilla_attn import Qwen3MoeRotaryEmbedding as VanillaRotaryEmbedding

# Import utility functions
from utils import (
    make_inputs,
    initialize_weights_for_models,
    initialize_kv_caches,
    build_cache_mask_4d,
    convert_mask_3d_to_4d,
    convert_mask_4d_to_3d
)


def compare_tensors(tensor1, tensor2, name="tensor", rtol=1e-3, atol=1e-3):
    """
    Compare two tensors and print detailed comparison results.
    
    Args:
        tensor1: First tensor
        tensor2: Second tensor
        name: Name of the tensor being compared
        rtol: Relative tolerance
        atol: Absolute tolerance
    
    Returns:
        Boolean indicating if tensors are close enough
    """
    print(f"\n{'='*60}")
    print(f"Comparing {name}")
    print(f"{'='*60}")
    
    # Check shapes
    if tensor1.shape != tensor2.shape:
        print(f"❌ Shape mismatch!")
        print(f"  Tensor 1 shape: {tensor1.shape}")
        print(f"  Tensor 2 shape: {tensor2.shape}")
        return False
    
    print(f"✓ Shape match: {tensor1.shape}")
    
    # Convert to same dtype for comparison
    t1 = tensor1.float().cpu()
    t2 = tensor2.float().cpu()
    
    # Calculate differences
    abs_diff = torch.abs(t1 - t2)
    rel_diff = abs_diff / (torch.abs(t1) + 1e-10)
    
    # Statistics
    print(f"\nDifference Statistics:")
    print(f"  Max absolute difference: {abs_diff.max().item():.6e}")
    print(f"  Mean absolute difference: {abs_diff.mean().item():.6e}")
    print(f"  Max relative difference: {rel_diff.max().item():.6e}")
    print(f"  Mean relative difference: {rel_diff.mean().item():.6e}")
    
    # Check if close
    is_close = torch.allclose(t1, t2, rtol=rtol, atol=atol)
    
    if is_close:
        print(f"✅ Tensors are close within tolerance (rtol={rtol}, atol={atol})")
    else:
        print(f"❌ Tensors differ beyond tolerance (rtol={rtol}, atol={atol})")
        
        # Show some examples of differences
        if abs_diff.max().item() > atol:
            max_idx = torch.unravel_index(abs_diff.argmax(), abs_diff.shape)
            print(f"\n  Example of maximum difference at index {max_idx}:")
            print(f"    Tensor 1: {t1[max_idx].item():.6f}")
            print(f"    Tensor 2: {t2[max_idx].item():.6f}")
            print(f"    Difference: {abs_diff[max_idx].item():.6e}")
    
    return is_close


def test_attention_parity():
    """
    Main test function to compare Score and Vanilla attention implementations.
    """
    print("\n" + "="*80)
    print(" ATTENTION IMPLEMENTATION COMPARISON TEST")
    print("="*80)
    
    # Configuration
    model_id = "Qwen/Qwen3-30B-A3B"
    batch_size = 1
    seq_length = 1  # Decoding scenario
    cache_length = 1024
    device = "cpu"
    
    print(f"\nTest Configuration:")
    print(f"  Model: {model_id}")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_length} (decoding)")
    print(f"  Cache length: {cache_length}")
    print(f"  Device: {device}")
    
    # Load configuration
    print("\n1. Loading model configuration...")
    config = AutoConfig.from_pretrained(
        model_id,
        torchscript=False,
        trust_remote_code=True,
    )
    config.batch_size = batch_size
    config.max_cache_len = cache_length
    
    # Print model architecture info
    print(f"\nModel Architecture:")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Num attention heads: {config.num_attention_heads}")
    print(f"  Num key-value heads: {config.num_key_value_heads}")
    print(f"  Head dim: {config.head_dim}")
    print(f"  Num hidden layers: {config.num_hidden_layers}")
    
    # Initialize models
    print("\n2. Initializing models...")
    vanilla_model = VanillaAttentionModel(model_id, config)
    score_model = ScoreAttentionModel(model_id, config)
    
    vanilla_model.to(device)
    score_model.to(device)
    
    vanilla_model.eval()
    score_model.eval()
    
    # Set trace_attn to None for both models
    vanilla_model.trace_attn = None
    score_model.trace_attn = None
    
    print("  ✓ Vanilla attention model initialized")
    print("  ✓ Score attention model initialized")
    
    # Initialize weights identically
    print("\n3. Initializing identical weights for both models...")
    initialize_weights_for_models(vanilla_model, score_model, config)
    print("  ✓ Weights initialized identically")
    
    # Create identical inputs
    print("\n4. Creating identical input tensors...")
    
    # For testing, let's use the first token generation scenario (position 0)
    # This avoids complications with pre-populated KV cache
    torch.manual_seed(42)  # Fixed seed for reproducibility
    
    # Create inputs for first token (position 0)
    hidden_states = torch.randn(batch_size, seq_length, config.hidden_size, 
                                dtype=torch.bfloat16, requires_grad=False).to(device)
    
    residual = torch.randn(batch_size, seq_length, config.hidden_size, 
                          dtype=torch.bfloat16, requires_grad=False).to(device)
    
    # Position IDs for first token
    position_ids = torch.zeros(1, seq_length, dtype=torch.long, requires_grad=False).to(device)
    
    # Cache position
    cache_position = torch.arange(0, cache_length, dtype=torch.long, requires_grad=False).to(device)
    
    # Current positions for mask creation (position 0)
    current_positions = torch.zeros(1, seq_length, dtype=torch.long, requires_grad=False).to(device)
    
    inputs = {
        "hidden_states": hidden_states,
        "residual": residual,
        "position_ids": position_ids,
        "cache_position": cache_position,
        "current_positions": current_positions,
        "current_position": 0,  # First token
        "seq_length": seq_length,
        "cache_length": cache_length
    }
    
    print("  ✓ Input tensors created (first token generation scenario)")
    
    # Initialize rotary embeddings
    print("\n5. Initializing rotary embeddings...")
    vanilla_rotary = VanillaRotaryEmbedding(config=config)
    score_rotary = ScoreRotaryEmbedding(config=config)
    
    # Ensure rotary embeddings have same parameters
    with torch.no_grad():
        score_rotary.inv_freq = vanilla_rotary.inv_freq.clone()
        score_rotary.attention_scaling = vanilla_rotary.attention_scaling
    
    # Generate position embeddings
    vanilla_pos_emb = vanilla_rotary(inputs["hidden_states"], inputs["position_ids"])
    score_pos_emb = score_rotary(inputs["hidden_states"], inputs["position_ids"])
    
    print("  ✓ Rotary embeddings initialized")
    
    # Verify position embeddings are identical
    cos_match = compare_tensors(vanilla_pos_emb[0], score_pos_emb[0], "Cosine embeddings")
    sin_match = compare_tensors(vanilla_pos_emb[1], score_pos_emb[1], "Sine embeddings")
    
    # Create attention masks
    print("\n6. Creating attention masks...")
    
    # Vanilla uses 4D mask
    vanilla_mask = build_cache_mask_4d(inputs["current_positions"], cache_length)
    
    # Score uses 3D mask
    score_mask = build_cache_mask_3d(inputs["current_positions"], cache_length)
    
    print(f"  Vanilla mask shape: {vanilla_mask.shape}")
    print(f"  Score mask shape: {score_mask.shape}")
    
    # Initialize KV caches
    print("\n7. Initializing KV caches...")
    
    # We need to test with empty cache (first token generation)
    # This simplifies the comparison as we don't need to match pre-populated caches
    
    # For vanilla attention, we'll use None (no past cache)
    vanilla_past_kv = None
    
    # For score attention, initialize empty KV cache
    # Format: (num_layers, num_key_value_heads, batch_size, max_cache_len, head_dim)
    score_key_cache = torch.zeros(
        config.num_hidden_layers, 
        config.num_key_value_heads,
        batch_size,
        cache_length,
        config.head_dim,
        dtype=torch.bfloat16,
        device=device
    )
    
    score_value_cache = torch.zeros(
        config.num_hidden_layers, 
        config.num_key_value_heads,
        batch_size,
        cache_length,
        config.head_dim,
        dtype=torch.bfloat16,
        device=device
    )
    
    # Set the KV cache in the score model
    score_model.attn.kv_cache = (score_key_cache, score_value_cache)
    
    # Score attention uses seq_info to indicate how much of the cache to use
    # For first token generation (no previous context), seq_info should be 0
    seq_info = torch.tensor(0, dtype=torch.long)
    
    print("  ✓ KV caches initialized")
    
    # Run inference
    print("\n8. Running inference...")
    
    with torch.no_grad():
        # Vanilla attention forward pass
        print("\n  Running vanilla attention...")
        vanilla_output = vanilla_model(
            hidden_states=inputs["hidden_states"],
            position_embeddings=vanilla_pos_emb,
            attention_mask=vanilla_mask,
            position_ids=inputs["position_ids"],
            past_key_values=vanilla_past_kv,
            cache_position=inputs["cache_position"]
        )
        print("  ✓ Vanilla attention completed")
        
        # Score attention forward pass
        print("\n  Running score attention...")
        score_output = score_model(
            hidden_states=inputs["hidden_states"],
            position_embeddings=score_pos_emb,
            attention_mask=score_mask,
            position_ids=inputs["position_ids"],
            past_key_values=seq_info,
            cache_position=inputs["cache_position"],
            residual=inputs["residual"]
        )
        print("  ✓ Score attention completed")
    
    # Compare outputs
    print("\n9. Comparing outputs...")
    
    # Extract output tensors
    vanilla_attn_output = vanilla_output[0]
    score_attn_output = score_output[0]
    
    # IMPORTANT: Score attention adds residual internally, vanilla doesn't
    # For fair comparison, we need to handle this difference
    
    print("\n  Note: Score attention adds residual internally, vanilla doesn't")
    print("  Adding residual to vanilla output for comparison...")
    
    # Add residual to vanilla output to match score attention behavior
    vanilla_attn_output_with_residual = vanilla_attn_output + inputs["residual"]
    
    # First, let's verify the raw attention outputs (before residual)
    # For this, we need to subtract residual from score output
    print("\n  Comparing raw attention outputs (without residual):")
    score_attn_without_residual = score_attn_output - inputs["residual"]
    raw_match = compare_tensors(
        vanilla_attn_output, 
        score_attn_without_residual,
        "Raw Attention Output (no residual)",
        rtol=1e-2,
        atol=1e-2
    )
    
    # Now compare the final outputs (both with residual added)
    print("\n  Comparing final outputs (both with residual):")
    final_match = compare_tensors(
        vanilla_attn_output_with_residual,
        score_attn_output,
        "Final Output (with residual)",
        rtol=1e-2,
        atol=1e-2
    )
    
    # Also show the residual contribution
    print("\n  Residual statistics:")
    print(f"    Residual norm: {inputs['residual'].norm().item():.6f}")
    print(f"    Vanilla output norm (no residual): {vanilla_attn_output.norm().item():.6f}")
    print(f"    Vanilla output norm (with residual): {vanilla_attn_output_with_residual.norm().item():.6f}")
    print(f"    Score output norm (with residual): {score_attn_output.norm().item():.6f}")
    
    # Summary
    print("\n" + "="*80)
    print(" TEST SUMMARY")
    print("="*80)
    
    # The key test is whether the raw attention outputs match
    # The final outputs should also match after adding residual to vanilla
    all_tests_passed = cos_match and sin_match and raw_match and final_match
    
    if all_tests_passed:
        print("\n✅ ALL TESTS PASSED!")
        print("Both attention implementations produce equivalent outputs.")
        print("\nKey findings:")
        print("  ✓ Position embeddings match exactly")
        print("  ✓ Raw attention outputs match (before residual)")
        print("  ✓ Final outputs match (after adding residual to vanilla)")
        print("\nNote: Score attention adds residual internally, vanilla doesn't.")
    else:
        print("\n⚠️  SOME TESTS FAILED")
        print("The implementations show differences beyond tolerance.")
        print("\nTest results:")
        print(f"  {'✓' if cos_match else '✗'} Cosine embeddings")
        print(f"  {'✓' if sin_match else '✗'} Sine embeddings")
        print(f"  {'✓' if raw_match else '✗'} Raw attention output (no residual)")
        print(f"  {'✓' if final_match else '✗'} Final output (with residual)")
        
        if not raw_match and final_match:
            print("\n⚠️  Raw outputs differ but final outputs match after residual")
            print("This might indicate numerical differences that are masked by the residual.")
        elif raw_match and not final_match:
            print("\n⚠️  Raw outputs match but final outputs differ")
            print("This might indicate an issue with residual addition.")
    
    print("\n" + "="*80 + "\n")
    
    return all_tests_passed


def test_with_different_configs():
    """
    Test with different configurations (batch sizes, sequence lengths, etc.)
    """
    print("\n" + "="*80)
    print(" TESTING MULTIPLE CONFIGURATIONS")
    print("="*80)
    
    configs_to_test = [
        {"batch_size": 1, "seq_length": 1, "cache_length": 256, "name": "Small cache decoding"},
        {"batch_size": 1, "seq_length": 1, "cache_length": 1024, "name": "Standard decoding"},
        {"batch_size": 1, "seq_length": 4, "cache_length": 1024, "name": "Multi-token generation"},
        {"batch_size": 2, "seq_length": 1, "cache_length": 512, "name": "Batch decoding"},
    ]
    
    results = []
    
    for config in configs_to_test:
        print(f"\n\nTesting: {config['name']}")
        print(f"  Config: batch={config['batch_size']}, seq={config['seq_length']}, cache={config['cache_length']}")
        
        # Run test with this configuration
        # (Would need to modify test_attention_parity to accept parameters)
        # For now, just print the configuration
        results.append({"config": config, "passed": None})
    
    print("\n" + "="*80)
    print(" Configuration test summary would go here")
    print("="*80)


if __name__ == "__main__":
    # Run main test
    success = test_attention_parity()
    
    # Optionally run additional configuration tests
    # test_with_different_configs()
    
    # Exit with appropriate code
    import sys
    sys.exit(0 if success else 1)