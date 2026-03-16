# Model Architecture Configuration

This document describes the GPT-style transformer model architecture used in the autoresearch project.

## Overview

The model is a decoder-only transformer with the following key features:
- **Grouped Query Attention (GQA)** with configurable KV heads
- **Sliding Window Attention** with alternating window patterns
- **Value Embeddings (ResFormer)** with alternating pattern per layer
- **Rotary Positional Embeddings (RoPE)**
- **Flash Attention 3** for efficient attention computation

## Architecture Parameters

### Runtime Configuration (train.py)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `DEPTH` | 8 | Number of transformer layers |
| `ASPECT_RATIO` | 64 | Base multiplier for model dimension calculation |
| `HEAD_DIM` | 128 | Target head dimension for attention |
| `DEVICE_BATCH_SIZE` | 128 | Per-device batch size for training |
| `WINDOW_PATTERN` | `"SSSL"` | Sliding window pattern (S=short, L=long) |

### Calculated Dimensions

Based on `DEPTH=8` and `ASPECT_RATIO=64`:

| Dimension | Calculation | Value |
|-----------|-------------|-------|
| Base dimension | `depth * ASPECT_RATIO` = 8 * 64 | 512 |
| Model dimension (`n_embd`) | round up to multiple of HEAD_DIM | 512 |
| Number of heads (`n_head`) | `n_embd / HEAD_DIM` = 512 / 128 | 4 |
| Number of KV heads (`n_kv_head`) | Same as `n_head` (GQA disabled) | 4 |
| Number of layers (`n_layer`) | Same as `DEPTH` | 8 |
| Vocabulary size | From tokenizer training | ~8,192 |
| Sequence length | Fixed constant from prepare.py | 2,048 |

## Model Components

### GPTConfig

```python
@dataclass
class GPTConfig:
    sequence_len: int = 2048      # Maximum sequence length
    vocab_size: int = 32768         # Vocabulary size (runtime: ~8192)
    n_layer: int = 12               # Number of layers (runtime: 8)
    n_head: int = 6                 # Number of attention heads (runtime: 4)
    n_kv_head: int = 6              # Number of KV heads (runtime: 4)
    n_embd: int = 768               # Embedding dimension (runtime: 512)
    window_pattern: str = "SSSL"      # Sliding window pattern
```

### CausalSelfAttention

The attention mechanism uses:

- **Multi-Head Attention**: `num_heads = n_embd / head_dim`
- **Grouped Query Attention (GQA)**: When `n_kv_head < n_head`, shares KV projections across query heads
- **Rotary Positional Embeddings (RoPE)**: Applied to Q and K projections
- **Sliding Window**: Configurable per layer via `window_pattern`
- **Value Embeddings (ResFormer)**: Alternating pattern where odd layers use value embeddings

```python
# Window pattern interpretation
window_pattern = "SSSL"  # Each char corresponds to one layer
# S = Short window (half of sequence length = 1024)
# L = Long window (full sequence length = 2048)

# Value embedding pattern
use_ve = (layer_idx % 2 == 1)  # Odd layers use value embeddings
```

### MLP

```python
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()  # ReLU^2 activation
        x = self.c_proj(x)
        return x
```

- Expansion ratio: 4x (standard transformer)
- Activation: ReLU² (square of ReLU)
- No bias terms

### Block (Transformer Layer)

Each transformer block consists of:
1. Pre-norm LayerNorm
2. CausalSelfAttention with residual connection
3. Pre-norm LayerNorm
4. MLP with residual connection

```python
class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)
```

### GPT Model

The full model structure:

```python
class GPT(nn.Module):
    def __init__(self, config):
        self.transformer = nn.ModuleDict({
            'wte': nn.Embedding(config.vocab_size, config.n_embd),  # Token embeddings
            'h': nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
            'ln_f': nn.LayerNorm(config.n_embd),
        })
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
```

- Token embeddings shared with output projection (weight tying)
- Final LayerNorm before output

## Optimizer Configuration

The model uses **MuonAdamW**, a hybrid optimizer:

| Parameter Group | Optimizer | Learning Rate | Weight Decay |
|---------------|-----------|-------------|--------------|
| 2D matrices (attn/mlp weights) | Muon | 0.02 | 0.0 |
| Embeddings & 1D/ND parameters | AdamW | 0.001 | 0.01 |
| Scalar parameters (bias, norms) | AdamW | 0.01 | 0.0 |

### Muon Optimizer

- Orthogonal gradient updates via Newton-Schulz iteration
- Momentum: 0.95
- 5 Newton-Schulz iterations for orthogonalization
- Applied only to 2D weight matrices (not embeddings)

### AdamW Optimizer

- Betas: (0.9, 0.95)
- Epsilon: 1e-8
- Learning rate schedule: Linear warmup (100 steps) then cosine decay

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Time budget | 300 seconds (5 minutes) |
| Total batch size | 524,288 tokens |
| Device batch size | 128 sequences |
| Gradient accumulation | `total_batch / (device_batch * sequence_len)` |
| Max sequence length | 2,048 |
| Evaluation tokens | 40 * 524,288 = 20,971,520 |

## Model Size Summary

For `DEPTH=8`, `ASPECT_RATIO=64`:

| Component | Parameters |
|-----------|------------|
| Token Embeddings | ~4.2M (8192 * 512) |
| 8 Transformer Blocks | ~42M |
| Output Head | Shared with embeddings |
| **Total** | **~46M parameters** |

## Key Design Decisions

1. **Aspect Ratio Scaling**: Model dimension scales linearly with depth (`dim = depth * 64`)
2. **Head Dimension**: Fixed at 128 for efficient Flash Attention
3. **Window Pattern**: Alternating short/long windows for efficiency/quality tradeoff
4. **Value Embeddings**: Only in odd layers to reduce compute while maintaining expressiveness
5. **ReLU²**: Non-standard activation chosen for simplicity and performance
6. **Muon + AdamW**: Hybrid optimizer for better optimization of different parameter types
