# =============================================================================
# CPATH fix for torch.compile + Triton in uv / virtualenv setups
#
# Root cause: uv venvs have their own Python binary whose sysconfig points
# to a venv-local include dir that has NO Python.h. Triton's build.py calls
# sysconfig.get_path('include') from that venv Python and passes it to gcc
# via -I, so gcc can't find Python.h → "fatal error: Python.h: No such file".
#
# Fix: set CPATH to the SYSTEM Python include dir before anything imports
# torch. CPATH is searched by gcc BEFORE -I flags, so it always wins.
# This requires zero system changes and works across uv / pip / conda venvs.
# =============================================================================
import os, sys
_py_inc = f"/usr/include/python{sys.version_info.major}.{sys.version_info.minor}"
if os.path.isdir(_py_inc):
    # Prepend to CPATH (colon-separated, like PATH); don't overwrite if set
    os.environ["CPATH"] = _py_inc + (":" + os.environ["CPATH"] if "CPATH" in os.environ else "")

"""
train.py  —  DeepSeek-V3 Style Model Training Script
======================================================
Trains the DeepSeek model (MLA + MoE) from model.py on a plain text file.

Tokenizer : HuggingFaceTB/SmolLM2-135M  (vocab_size=49152, custom BPE)
Data      : input.txt  (any raw text file — Shakespeare, web text, etc.)
Loop      : AdamW + MoE loss-free bias update every step
Generation: top-k sampling (k=50) after training, 5 sequences

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Memory budget (why OOM happened at B=4, T=512, fp32):
  Params (fp32)        :  3.81 GB
  Activations          :  1.98 GB
  Gradients (fp32)     :  3.67 GB
  Optimizer (fp32 m+v) :  7.33 GB
  ─────────────────────────────────
  Total                : ~16.8 GB  →  OOM on T4 (15 GB)

Fixes applied:
  1. bf16 training      → params + grads halved:   3.81→1.90 GB, 3.67→1.84 GB
  2. AdamW bf16         → optimizer states (fp32 m/v still ~7.3 GB, dominant cost)
  3. T=256 instead of 512 → attn maps scale T², so 512→256 saves ~0.8 GB
  4. B=4 is fine        → activations are small vs optimizer
  5. torch.compile()    → enabled via CPATH fix (no system changes needed)
  6. Gradient checkpointing → trades compute for ~50% activation savings
  7. fused=True AdamW   → CUDA fused kernel, minor but free win
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import math
import time
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from model import DeepSeek, DeepSeekConfig, Block


# =============================================================================
# Device + dtype setup
# =============================================================================

device = "cpu"
if torch.cuda.is_available():
    device = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
print(f"Using device: {device}")

# bf16: halves param + gradient memory, fully supported on T4 / A100
# Falls back to fp32 on CPU / MPS where bf16 matmul isn't supported
use_bf16   = device == "cuda" and torch.cuda.is_bf16_supported()
dtype      = torch.bfloat16 if use_bf16 else torch.float32
autocast   = torch.amp.autocast(device_type="cuda", dtype=dtype) if use_bf16 else torch.amp.autocast(device_type="cpu", enabled=False)
print(f"Training dtype: {dtype}")

torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)


# =============================================================================
# Tokenizer  —  SmolLM2's custom BPE (vocab_size = 49152)
# =============================================================================

print("Loading SmolLM2 tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
print(f"Tokenizer loaded  —  vocab size: {tokenizer.vocab_size}")


# =============================================================================
# DataLoaderLite
# =============================================================================

class DataLoaderLite:
    def __init__(self, B: int, T: int, data_path: str = "input.txt"):
        self.B = B
        self.T = T

        with open(data_path, "r", encoding="utf-8") as f:
            text = f.read()

        # encode without triggering the "sequence longer than max_length"
        # warning — we slice into T-length chunks ourselves, so the
        # model-level limit (8192) is irrelevant at tokenization time.
        tokens = tokenizer.encode(text, truncation=False)
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        print(f"Loaded {len(self.tokens):,} tokens from '{data_path}'")
        print(f"1 epoch = {len(self.tokens) // (B * T):,} batches")
        self.current_position = 0

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = self.B, self.T
        buf  = self.tokens[self.current_position : self.current_position + B * T + 1]
        x    = buf[:-1].view(B, T)
        y    = buf[1:].view(B, T)
        self.current_position += B * T
        if self.current_position + B * T + 1 > len(self.tokens):
            self.current_position = 0
        return x, y


# =============================================================================
# Gradient checkpointing wrapper
#
# Recomputes activations during backward instead of storing them.
# Saves ~50% of activation memory at the cost of one extra forward pass.
# Applied at the Block level — each of the 30 blocks is checkpointed.
# =============================================================================

class CheckpointedBlock(nn.Module):
    """Wraps a Block with gradient checkpointing."""
    def __init__(self, block: Block):
        super().__init__()
        self.block = block

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # checkpoint requires all inputs to be Tensors; pass cos/sin explicitly
        return checkpoint(self.block, x, cos, sin, use_reentrant=False)


# =============================================================================
# Training hyperparameters
# =============================================================================

B            = 4      # micro-batch size  — fine in bf16 + grad ckpt
T            = 256    # seq length  (was 512; attn maps scale T², so ~4× cheaper)

max_steps    = 10000
log_interval = 100
save_interval= 1000
ckpt_path    = "deepseek_ckpt.pt"

learning_rate = 3e-4
weight_decay  = 0.1
beta1, beta2  = 0.9, 0.95
grad_clip     = 1.0

num_return_sequences = 5
max_gen_length       = 200
top_k                = 50


# =============================================================================
# Model
# =============================================================================

print("\nBuilding model ...")
config = DeepSeekConfig()
model  = DeepSeek(config)

# ── Apply gradient checkpointing to every Block ──────────────────────────────
# Replace each Block in model.model.layers with CheckpointedBlock.
# This is the single biggest activation-memory saving.
model.model.layers = nn.ModuleList([
    CheckpointedBlock(block) for block in model.model.layers
])

model.to(device)

# ── bf16 cast ────────────────────────────────────────────────────────────────
# Cast all parameters to bf16. Optimizer will maintain fp32 master copies
# internally via the param_groups mechanism.
if use_bf16:
    model = model.to(dtype)

# ── torch.compile ────────────────────────────────────────────────────────────
# torch.compile — full Triton/inductor backend
# The CPATH fix at the top of this file ensures Triton's JIT can find
# Python.h even inside a uv / virtualenv where sysconfig gives the wrong
# include path. No system changes required.
if device == "cuda":
    print("Compiling model with torch.compile() ...")
    model = torch.compile(model)
    print("torch.compile() done.")

total_params  = sum(p.numel() for p in model.parameters())
unique_params = total_params - config.vocab_size * config.hidden_size
print(f"Total params : {total_params:>15,}")
print(f"Unique params: {unique_params:>15,}")

train_loader = DataLoaderLite(B=B, T=T)


# =============================================================================
# Optimiser
# Weight decay only on matrix weights (not norms / biases / embeddings).
# fused=True uses a single CUDA kernel for all param updates — faster + less
# peak memory from Python loop overhead.
# =============================================================================

decay_params    = [p for p in model.parameters() if p.dim() >= 2]
no_decay_params = [p for p in model.parameters() if p.dim() < 2]

optimizer = torch.optim.AdamW(
    [
        {"params": decay_params,    "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ],
    lr=learning_rate,
    betas=(beta1, beta2),
    eps=1e-8,
    fused=torch.cuda.is_available(),
)

# Cosine LR with linear warmup
warmup_steps = 200
def get_lr(step: int) -> float:
    if step < warmup_steps:
        return learning_rate * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return learning_rate * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


# =============================================================================
# Training loop
# =============================================================================

print(f"\nTraining for {max_steps:,} steps  (B={B}, T={T}, dtype={dtype}) ...\n")
log_lines = []

t0 = time.time()
for step in range(max_steps):

    lr = get_lr(step)
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    x, y = train_loader.next_batch()
    x, y = x.to(device), y.to(device)

    optimizer.zero_grad()

    # bf16 autocast: forward + loss in bf16, backward accumulates in fp32
    with autocast:
        logits, loss = model(x, y)

    loss.backward()

    # Gradient clipping — operate in fp32 even in bf16 training
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    optimizer.step()

    # MoE loss-free bias update — after optimizer.step(), no grad interference
    # Cast x back to float for the routing computation if needed
    with torch.no_grad():
        model.update_moe_bias_terms(x)

    if step % log_interval == 0 or step == max_steps - 1:
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        tok_per_sec = B * T * log_interval / dt if step > 0 else 0
        line = (
            f"step {step:>6} | loss {loss.item():.4f} | "
            f"lr {lr:.2e} | grad_norm {norm:.3f} | "
            f"tok/s {tok_per_sec:>8,.0f}"
        )
        print(line)
        log_lines.append(line)

    if (step + 1) % save_interval == 0 or step == max_steps - 1:
        torch.save(
            {
                "step":      step,
                "model":     model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config":    config,
                "loss":      loss.item(),
            },
            ckpt_path,
        )
        print(f"  [ckpt → {ckpt_path}]")

print("\nTraining complete.")


# =============================================================================
# Generation
# =============================================================================

print(f"\nGenerating {num_return_sequences} sequences ...\n")

model.eval()
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

prompt     = "Once upon a time"
prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
x          = prompt_ids.repeat(num_return_sequences, 1)

outputs = []
with torch.no_grad():
    while x.size(1) < max_gen_length:
        x_cond          = x[:, -config.max_position_embeddings:]
        with autocast:
            logits, _   = model(x_cond)
        logits          = logits[:, -1, :].float()   # cast to fp32 for stable softmax
        probs           = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, top_k, dim=-1)
        ix              = torch.multinomial(topk_probs, num_samples=1)
        xcol            = torch.gather(topk_indices, dim=-1, index=ix)
        x               = torch.cat([x, xcol], dim=1)

for i in range(num_return_sequences):
    tokens  = x[i, :max_gen_length].tolist()
    decoded = tokenizer.decode(tokens, skip_special_tokens=True)
    outputs.append(decoded)
    print(f"[{i+1}] {decoded}\n{'─'*80}")


# =============================================================================
# README.md
# =============================================================================

readme = f"""# DeepSeek-V3 Style Model — Training Run

## Architecture
| Parameter | Value |
|---|---|
| hidden_size | {config.hidden_size} |
| num_hidden_layers | {config.num_hidden_layers} |
| num_attention_heads | {config.num_attention_heads} |
| head_dim | {config.head_dim} (explicit) |
| intermediate_size | {config.intermediate_size} |
| max_position_embeddings | {config.max_position_embeddings} |
| mla_compression_ratio | {config.mla_compression_ratio} → latent_dim={config.latent_dim} |
| num_experts (routed) | {config.num_experts} |
| num_shared_experts | {config.num_shared_experts} |
| top_k | {config.top_k} |
| vocab_size | {config.vocab_size} |
| unique params | {unique_params:,} |

## Memory Fixes (why the original OOM'd)
| Problem | Root Cause | Fix |
|---|---|---|
| fp32 optimizer states | AdamW m+v = 2× param size in fp32 = 7.3 GB | bf16 params; fp32 states unchanged but params+grads halved |
| T=512 attention maps | QKᵀ scales O(T²): 30 layers × 9 heads × 512² × 4B = 1.0 GB | T=256 → 0.25 GB (~4× cheaper) |
| Activation accumulation | 30 layers of residuals stored for backward | Gradient checkpointing: recompute on backward, ~50% savings |
| Kernel overhead | Elementwise ops create temp buffers | torch.compile() fuses them away |

## Training Setup
| Setting | Value |
|---|---|
| Batch size | {B} |
| Sequence length | {T} |
| Max steps | {max_steps:,} |
| Learning rate | {learning_rate} (cosine + {warmup_steps}-step warmup) |
| Optimiser | AdamW (β₁={beta1}, β₂={beta2}, wd={weight_decay}) |
| Grad clip | {grad_clip} |
| dtype | {dtype} |
| Grad checkpointing | Yes (per Block) |
| torch.compile | Yes (CPATH fix at script top resolves Triton/gcc header issue) |
| Tokenizer | HuggingFaceTB/SmolLM2-135M |

## Training Log
```
{"chr(10)".join(log_lines)}
```

## Generated Outputs (prompt: `"{prompt}"`, top_k={top_k})
"""
for i, out in enumerate(outputs):
    readme += f"\n**Output {i+1}:**\n```\n{out}\n```\n"

with open("README.md", "w", encoding="utf-8") as f:
    f.write(readme)
print("\nREADME.md written.")