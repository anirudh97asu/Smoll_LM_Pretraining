# smollm2_deepseek_training

A from-scratch PyTorch implementation of a **DeepSeek-V3 style language model** — featuring Multi-Head Latent Attention (MLA), Mixture-of-Experts (MoE) with loss-free load balancing, GQA, SwiGLU, RMSNorm, and RoPE — trained on a free Kaggle T4 GPU.

The architecture parameters are matched to the SmolLM2-135M weight shapes and tokenizer, while the design follows DeepSeek-V3's efficiency innovations.

---

## Repository Structure

```
smollm2_deepseek_training/
├── model.py                     # Full architecture: MLA, MoE, RoPE, SwiGLU, RMSNorm
├── train.py                     # Training loop: AdamW, cosine LR, grad checkpointing, bf16
├── deepseek_v3_final_updated.py # Architecture iteration / reference
├── smollm2.ipynb                # Exploration notebook
├── input.txt                    # Training corpus (Shakespeare)
├── smoll_lm.pt                  # Saved model checkpoint
├── smollm2_weights_and_config/  # SmolLM2-135M weights + config for tokenizer
├── __huggingface_repos__.json   # HF repo metadata
├── pyproject.toml               # uv-managed project config
└── Results_README.md            # Detailed training results (absorbed below)
```

---

## Quickstart

```bash
# Clone and set up environment (uv)
git clone <repo-url>
cd smollm2_deepseek_training
uv sync

# Train
python train.py

# Generate (see smollm2.ipynb for interactive inference)
```

> **Triton / libcuda fix:** `train.py` patches `triton.knobs.build.impl` at the top of the script to resolve a missing `libcuda.so` error when using `torch.compile()` on some Linux setups. No manual action needed.

---

## Architecture

| Parameter | Value |
|---|---|
| hidden_size | 768 |
| num_hidden_layers | 30 |
| num_attention_heads | 9 |
| head_dim | 64 (explicit) |
| intermediate_size | 1536 |
| max_position_embeddings | 2048 |
| mla_compression_ratio | 8 → latent_dim=96 |
| num_experts (routed) | 8 |
| num_shared_experts | 1 |
| top_k | 2 |
| vocab_size | 49152 |
| **Total unique params** | **984,223,488** |

Key design choices:
- **MLA** compresses the KV cache by 8× via a low-rank latent projection, reducing memory pressure during long-context inference
- **MoE** uses sigmoid routing with per-expert bias updates for loss-free load balancing (no auxiliary loss term)
- **RoPE** positional encoding with explicit `head_dim=64`
- **SwiGLU** feed-forward activations in both shared and routed experts

---

## Memory Fixes (why the original OOM'd)

| Problem | Root Cause | Fix |
|---|---|---|
| fp32 optimizer states | AdamW m+v = 2× param size in fp32 = 7.3 GB | bf16 params; fp32 states unchanged but params+grads halved |
| T=512 attention maps | QKᵀ scales O(T²): 30 layers × 9 heads × 512² × 4B = 1.0 GB | T=256 → 0.25 GB (~4× cheaper) |
| Activation accumulation | 30 layers of residuals stored for backward | Gradient checkpointing: recompute on backward, ~50% savings |
| Kernel overhead | Elementwise ops create temp buffers | `torch.compile()` fuses them away |

---

## Training Setup

| Setting | Value |
|---|---|
| Batch size | 2 |
| Sequence length | 128 |
| Max steps | 10,000 |
| Learning rate | 3e-4 (cosine decay + 200-step warmup) |
| Optimiser | AdamW (β₁=0.9, β₂=0.95, wd=0.1) |
| Grad clip | 1.0 |
| dtype | `torch.bfloat16` |
| Grad checkpointing | Yes (per Block) |
| `torch.compile` | Yes (CPATH fix at script top) |
| Tokenizer | `HuggingFaceTB/SmolLM2-135M` |

---

## Training Log

Loss started at ~10.9 (random init) and converged to ~3.7 over 10,000 steps on a Kaggle T4 GPU at ~110–120 tok/s.

<details>
<summary>Full step log (click to expand)</summary>

```
step      0 | loss 10.9277 | lr 1.50e-06 | grad_norm 73.000 | tok/s        0
step    100 | loss 5.4922  | lr 1.51e-04 | grad_norm  5.094 | tok/s      105
step    200 | loss 5.3573  | lr 3.00e-04 | grad_norm  4.281 | tok/s      106
step    300 | loss 5.4890  | lr 3.00e-04 | grad_norm  9.750 | tok/s      110
step    400 | loss 5.9566  | lr 3.00e-04 | grad_norm  2.031 | tok/s      110
step    500 | loss 4.1819  | lr 2.99e-04 | grad_norm  2.141 | tok/s      109
step    600 | loss 5.1591  | lr 2.99e-04 | grad_norm  2.188 | tok/s      111
step    700 | loss 4.6712  | lr 2.98e-04 | grad_norm  2.062 | tok/s      113
step    800 | loss 5.5533  | lr 2.98e-04 | grad_norm  1.992 | tok/s      112
step    900 | loss 5.3789  | lr 2.97e-04 | grad_norm  4.969 | tok/s      113
step   1000 | loss 6.0913  | lr 2.96e-04 | grad_norm  2.250 | tok/s      109
step   1100 | loss 4.9429  | lr 2.94e-04 | grad_norm  1.914 | tok/s      114
step   1200 | loss 4.5375  | lr 2.93e-04 | grad_norm  7.969 | tok/s      113
step   1300 | loss 5.8559  | lr 2.92e-04 | grad_norm  1.883 | tok/s      112
step   1400 | loss 3.9696  | lr 2.90e-04 | grad_norm  2.047 | tok/s      114
step   1500 | loss 5.2752  | lr 2.88e-04 | grad_norm  2.109 | tok/s      113
step   1600 | loss 4.5745  | lr 2.87e-04 | grad_norm  1.953 | tok/s      111
step   1700 | loss 5.2968  | lr 2.85e-04 | grad_norm  2.766 | tok/s      110
step   1800 | loss 3.8932  | lr 2.83e-04 | grad_norm  1.984 | tok/s      112
step   1900 | loss 4.4500  | lr 2.80e-04 | grad_norm  1.969 | tok/s      117
step   2000 | loss 4.7211  | lr 2.78e-04 | grad_norm  2.156 | tok/s      113
step   2100 | loss 5.2631  | lr 2.76e-04 | grad_norm  2.344 | tok/s      117
step   2200 | loss 4.5388  | lr 2.73e-04 | grad_norm  2.266 | tok/s      117
step   2300 | loss 4.3215  | lr 2.71e-04 | grad_norm  2.062 | tok/s      119
step   2400 | loss 4.5157  | lr 2.68e-04 | grad_norm  2.312 | tok/s      121
step   2500 | loss 4.9144  | lr 2.65e-04 | grad_norm  2.281 | tok/s      119
step   2600 | loss 4.1250  | lr 2.62e-04 | grad_norm  1.922 | tok/s      121
step   2700 | loss 4.6014  | lr 2.59e-04 | grad_norm  1.906 | tok/s      120
step   2800 | loss 3.6315  | lr 2.56e-04 | grad_norm  2.656 | tok/s      120
step   2900 | loss 4.7963  | lr 2.53e-04 | grad_norm  2.281 | tok/s      120
step   3000 | loss 4.2544  | lr 2.49e-04 | grad_norm  1.812 | tok/s      113
step   3100 | loss 3.8167  | lr 2.46e-04 | grad_norm  2.516 | tok/s      120
step   3200 | loss 4.7942  | lr 2.42e-04 | grad_norm  1.883 | tok/s      122
step   3300 | loss 4.5577  | lr 2.39e-04 | grad_norm  3.094 | tok/s      124
step   3400 | loss 4.9358  | lr 2.35e-04 | grad_norm  2.016 | tok/s      120
step   3500 | loss 4.9107  | lr 2.31e-04 | grad_norm  2.016 | tok/s      122
step   3600 | loss 5.2111  | lr 2.27e-04 | grad_norm  2.188 | tok/s      120
step   3700 | loss 3.6556  | lr 2.24e-04 | grad_norm  2.156 | tok/s      122
step   3800 | loss 4.0779  | lr 2.20e-04 | grad_norm  1.945 | tok/s      120
step   3900 | loss 4.2739  | lr 2.16e-04 | grad_norm  2.141 | tok/s      122
step   4000 | loss 4.6895  | lr 2.12e-04 | grad_norm  2.125 | tok/s      116
step   4100 | loss 4.2694  | lr 2.08e-04 | grad_norm  1.914 | tok/s      120
step   4200 | loss 3.8695  | lr 2.03e-04 | grad_norm  1.875 | tok/s      119
step   4300 | loss 3.9009  | lr 1.99e-04 | grad_norm  1.789 | tok/s      118
step   4400 | loss 3.8707  | lr 1.95e-04 | grad_norm  1.797 | tok/s      118
step   4500 | loss 3.5082  | lr 1.91e-04 | grad_norm  1.836 | tok/s      120
step   4600 | loss 4.0845  | lr 1.87e-04 | grad_norm  2.078 | tok/s      123
step   4700 | loss 3.9936  | lr 1.82e-04 | grad_norm  1.828 | tok/s      120
step   4800 | loss 3.9854  | lr 1.78e-04 | grad_norm  1.867 | tok/s      119
step   4900 | loss 4.6587  | lr 1.74e-04 | grad_norm  1.938 | tok/s      119
step   5000 | loss 4.1996  | lr 1.69e-04 | grad_norm  2.312 | tok/s      115
step   5100 | loss 5.5717  | lr 1.65e-04 | grad_norm  2.438 | tok/s      120
step   5200 | loss 3.8558  | lr 1.61e-04 | grad_norm  1.969 | tok/s      120
step   5300 | loss 4.7278  | lr 1.56e-04 | grad_norm  2.094 | tok/s      121
step   5400 | loss 3.6410  | lr 1.52e-04 | grad_norm  2.125 | tok/s      123
step   5500 | loss 3.4590  | lr 1.48e-04 | grad_norm  1.883 | tok/s      118
step   5600 | loss 2.7312  | lr 1.43e-04 | grad_norm  1.672 | tok/s      118
step   5700 | loss 4.3730  | lr 1.39e-04 | grad_norm  2.234 | tok/s      117
step   5800 | loss 4.5955  | lr 1.35e-04 | grad_norm  2.297 | tok/s      118
step   5900 | loss 3.5541  | lr 1.31e-04 | grad_norm  1.875 | tok/s      121
step   6000 | loss 4.0039  | lr 1.27e-04 | grad_norm  2.719 | tok/s      115
step   6100 | loss 3.5631  | lr 1.22e-04 | grad_norm  2.047 | tok/s      117
step   6200 | loss 4.2477  | lr 1.18e-04 | grad_norm  2.094 | tok/s      118
step   6300 | loss 4.3920  | lr 1.14e-04 | grad_norm  2.062 | tok/s      119
step   6400 | loss 4.3946  | lr 1.10e-04 | grad_norm  2.297 | tok/s      118
step   6500 | loss 3.6562  | lr 1.06e-04 | grad_norm  2.719 | tok/s      117
step   6600 | loss 2.7758  | lr 1.03e-04 | grad_norm  1.852 | tok/s      118
step   6700 | loss 3.8465  | lr 9.88e-05 | grad_norm  1.938 | tok/s      119
step   6800 | loss 3.2155  | lr 9.50e-05 | grad_norm  1.883 | tok/s      119
step   6900 | loss 3.4060  | lr 9.14e-05 | grad_norm  2.062 | tok/s      117
step   7000 | loss 3.2090  | lr 8.78e-05 | grad_norm  1.812 | tok/s      110
step   7100 | loss 4.2859  | lr 8.43e-05 | grad_norm  2.422 | tok/s      115
step   7200 | loss 4.2816  | lr 8.08e-05 | grad_norm  2.312 | tok/s      117
step   7300 | loss 3.2981  | lr 7.75e-05 | grad_norm  2.031 | tok/s      120
step   7400 | loss 3.4841  | lr 7.42e-05 | grad_norm  2.078 | tok/s      116
step   7500 | loss 3.4164  | lr 7.11e-05 | grad_norm  2.578 | tok/s      115
step   7600 | loss 3.2184  | lr 6.80e-05 | grad_norm  2.219 | tok/s      116
step   7700 | loss 3.3109  | lr 6.51e-05 | grad_norm  2.250 | tok/s      117
step   7800 | loss 2.9965  | lr 6.22e-05 | grad_norm  2.047 | tok/s      116
step   7900 | loss 3.5465  | lr 5.95e-05 | grad_norm  2.531 | tok/s      116
step   8000 | loss 4.5488  | lr 5.68e-05 | grad_norm  2.406 | tok/s      112
step   8100 | loss 3.4875  | lr 5.43e-05 | grad_norm  2.203 | tok/s      117
step   8200 | loss 4.2600  | lr 5.19e-05 | grad_norm  2.891 | tok/s      116
step   8300 | loss 3.3552  | lr 4.96e-05 | grad_norm  2.078 | tok/s      115
step   8400 | loss 2.9480  | lr 4.74e-05 | grad_norm  2.078 | tok/s      113
step   8500 | loss 3.9354  | lr 4.53e-05 | grad_norm  2.391 | tok/s      114
step   8600 | loss 4.1933  | lr 4.34e-05 | grad_norm  2.547 | tok/s      118
step   8700 | loss 4.2888  | lr 4.16e-05 | grad_norm  3.172 | tok/s      117
step   8800 | loss 3.2308  | lr 3.99e-05 | grad_norm  2.031 | tok/s      115
step   8900 | loss 4.5217  | lr 3.83e-05 | grad_norm  2.734 | tok/s      113
step   9000 | loss 3.1145  | lr 3.69e-05 | grad_norm  2.656 | tok/s      109
step   9100 | loss 3.5784  | lr 3.56e-05 | grad_norm  2.359 | tok/s      114
step   9200 | loss 3.3223  | lr 3.44e-05 | grad_norm  2.078 | tok/s      115
step   9300 | loss 4.6070  | lr 3.34e-05 | grad_norm  3.172 | tok/s      116
step   9400 | loss 3.5882  | lr 3.25e-05 | grad_norm  2.344 | tok/s      116
step   9500 | loss 3.6262  | lr 3.17e-05 | grad_norm  2.594 | tok/s      116
step   9600 | loss 3.1673  | lr 3.11e-05 | grad_norm  2.203 | tok/s      115
step   9700 | loss 3.6190  | lr 3.06e-05 | grad_norm  2.328 | tok/s      113
step   9800 | loss 3.0477  | lr 3.03e-05 | grad_norm  2.250 | tok/s      113
step   9900 | loss 3.7519  | lr 3.01e-05 | grad_norm  2.516 | tok/s      114
step   9999 | loss 3.7091  | lr 3.00e-05 | grad_norm  2.516 | tok/s      118
```

</details>

---

## Generated Outputs

Prompt: `"Once upon a time"`, sampling with `top_k=50`. The model was trained on Shakespeare, so outputs reflect that distribution.

<details>
<summary>5 sample outputs (click to expand)</summary>

**Output 1**
```
Once upon a time,
As I have in such a throne were now
Than it would be in more words.

Nurse:
To put the bride but this my cousin's hand
And this good will of my house a golden prince.

LADY CAPULET:
Nay, so have I your father's.
...
```

**Output 2**
```
Once upon a time of her's death;
I warrant thee not I in theber here
To see my master for my house:
I have a house to all my grief,
For both my face, is in our sight,
...
```

**Output 3**
```
Once upon a time.

Nurse:
But I fear, I would be satisfied.

Nurse:
O love, I know no more than it doth;
And yet I am to be thy wife, we must:
...
```

**Output 4**
```
Once upon a time to take death.

CAPULET:
O, here's my mind: he will keep her be there,
As I could so so.
...
```

**Output 5**
```
Once upon a time:
I pray you, if then be patient not so,
How well the sever ist. I see, it is more
and too? give me she, that lives's the world's dead?
...
```

</details>

The outputs show clear Shakespearean structure (character names, iambic cadence, thematic vocabulary) despite the model never being pretrained — confirming that the architecture and training pipeline are functioning correctly on this corpus.

---

## Hardware

| Component | Spec |
|---|---|
| GPU | Kaggle T4 (16 GB VRAM, free tier) |
| Training throughput | ~110–120 tok/s |

---

## References

- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) — tokenizer and weight shapes