"""
DeepSeek-V3 Style Architecture
================================
SmolLM2 backbone upgraded with:
  • Multi-Head Latent Attention (MLA)  — low-rank KV compression + decoupled RoPE
  • Mixture of Experts (MoE)           — shared + routed experts
  • Loss-free load balancing           — adaptive routing bias, no auxiliary loss

Target config (matches instructor params):
  hidden_size          = 768
  num_hidden_layers    = 30
  num_attention_heads  = 9
  head_dim             = 64   (explicit — does NOT equal hidden//heads)
  intermediate_size    = 1536
  max_position_embeddings = 2048
  mla_compression_ratio   = 8   → latent_dim = 768//8 = 96
  num_experts          = 8
  num_shared_experts   = 1
  top_k                = 2
  vocab_size           = 49152
"""

from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class DeepSeekConfig:
    # Core dimensions
    hidden_size: int        = 768    # residual stream width
    intermediate_size: int  = 1536   # MoE expert FFN hidden dim
    # Depth
    num_hidden_layers: int  = 30
    # Attention
    num_attention_heads: int = 9
    head_dim: int            = 64    # explicit — 9 × 64 = 576 ≠ hidden_size=768
                                     # o_proj maps 576 → 768
    mla_compression_ratio: int = 8   # latent_dim = hidden_size // ratio = 96
    # Sequence
    vocab_size: int              = 49152
    max_position_embeddings: int = 2048
    # RoPE
    rope_theta: float  = 100000.0
    # Norms
    rms_norm_eps: float = 1e-5
    # MoE
    num_experts: int        = 8   # routed experts
    num_shared_experts: int = 1   # always-active experts
    top_k: int              = 2   # routed experts per token
    # Misc
    attention_bias: bool     = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True

    @property
    def latent_dim(self) -> int:
        """MLA bottleneck — the 'D' dimension in the D×U decomposition."""
        return self.hidden_size // self.mla_compression_ratio  # 768//8 = 96

    @property
    def rope_head_dim(self) -> int:
        """Half of head_dim — RoPE is applied only to this positional sub-vector."""
        return self.head_dim // 2  # 64//2 = 32

    @property
    def content_head_dim(self) -> int:
        """The content (non-RoPE) portion of each head."""
        return self.head_dim - self.rope_head_dim  # 64 - 32 = 32

    @property
    def attn_output_dim(self) -> int:
        """Output of attention heads before o_proj."""
        return self.num_attention_heads * self.head_dim  # 9 × 64 = 576


# =============================================================================
# RMSNorm
#
# Simpler and cheaper than LayerNorm:
#   out = x / rms(x) * weight,   rms(x) = sqrt(mean(x²) + eps)
# No mean subtraction, no additive bias.
# =============================================================================

class RMSNorm(nn.Module):

    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.eps    = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x / rms) * self.weight


# =============================================================================
# RoPE  (Rotary Positional Embeddings)
#
# Encodes position by rotating Q and K before the dot-product.
# For dim D, treat as D/2 complex numbers and multiply by e^{i·m·θⱼ}
# where θⱼ = 1 / rope_theta^(2j/D).
#
# In MLA, RoPE is applied only to the *positional sub-vector* (rope_head_dim=32),
# which is then concatenated with the content sub-vector to form full head_dim=64.
# =============================================================================

def precompute_rope_freqs(
        head_dim: int,
        max_seq_len: int,
        rope_theta: float = 100000.0,
        device: torch.device = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (cos, sin), each shape (max_seq_len, head_dim).
    head_dim here is rope_head_dim (32).
    """
    inv_freq  = 1.0 / (rope_theta ** (
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
    ))                                              # (head_dim//2,)
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs     = torch.outer(positions, inv_freq)   # (max_seq_len, head_dim//2)
    freqs     = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)
    return freqs.cos(), freqs.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    x:   (B, n_heads, T, rope_head_dim)
    cos: (T, rope_head_dim)
    sin: (T, rope_head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, rope_head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return x * cos + rotate_half(x) * sin


# =============================================================================
# Multi-Head Latent Attention (MLA)  —  DeepSeek-V3 style
#
# Core insight: the full KV projection matrix M is factored as M = U @ D.
#   D (compress)  : hidden_size  → latent_dim   (768 → 96)
#   U (uncompress): latent_dim   → head content  (96 → n_heads × content_hdim)
# Only the latent vector (96-dim) needs to be cached, not the full KV.
#
# RoPE decoupling:
#   Each Q and K is split into a content half and a positional half.
#   RoPE is applied only to the positional half (rope_head_dim=32).
#   They are then concatenated → full head_dim=64.
#   rope_k is projected from the original x (not the latent) to preserve
#   absolute position information before compression.
#
# Projection shapes  (hidden=768, latent=96, head_dim=64,
#                     rope_hdim=32, content_hdim=32, n_heads=9):
#
#   kv_proj_d : (768 → 96)    compress x into KV latent
#   q_proj_d  : (768 → 96)    compress x into Q  latent
#   k_proj_u  : (96  → 288)   uncompress K content  (9 × 32)
#   q_proj_u  : (96  → 288)   uncompress Q content  (9 × 32)
#   v_proj_u  : (96  → 576)   uncompress V          (9 × 64)
#   rope_k    : (768 → 288)   K positional component, from original x
#   rope_q    : (96  → 288)   Q positional component, from q latent
#   o_proj    : (576 → 768)   reassemble heads → hidden_size
#               ^^^  = n_heads × head_dim = 9 × 64 = 576
# =============================================================================

class MultiHeadLatentAttention(nn.Module):

    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.n_heads      = config.num_attention_heads   # 9
        self.head_dim     = config.head_dim              # 64
        self.hidden_size  = config.hidden_size           # 768
        self.latent_dim   = config.latent_dim            # 96
        self.rope_hdim    = config.rope_head_dim         # 32
        self.content_hdim = config.content_head_dim      # 32
        self.attn_out_dim = config.attn_output_dim       # 576 (= 9 × 64)
        self.attn_dropout = config.attention_dropout

        # ---- Compression (D matrices) ----
        self.kv_proj_d = nn.Linear(config.hidden_size, self.latent_dim, bias=False)
        self.q_proj_d  = nn.Linear(config.hidden_size, self.latent_dim, bias=False)

        # ---- Uncompression (U matrices) ----
        self.k_proj_u = nn.Linear(self.latent_dim, self.n_heads * self.content_hdim, bias=False)
        self.q_proj_u = nn.Linear(self.latent_dim, self.n_heads * self.content_hdim, bias=False)
        self.v_proj_u = nn.Linear(self.latent_dim, self.n_heads * self.head_dim,     bias=False)

        # ---- RoPE positional projections ----
        self.rope_k = nn.Linear(config.hidden_size, self.n_heads * self.rope_hdim, bias=False)
        self.rope_q = nn.Linear(self.latent_dim,    self.n_heads * self.rope_hdim, bias=False)

        # ---- Output projection: attn_out_dim (576) → hidden_size (768) ----
        self.o_proj = nn.Linear(self.attn_out_dim, config.hidden_size, bias=False)
        self.o_proj.DEEPSEEK_SCALE_INIT = 1

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # 1. Compress into latents
        kv_d = self.kv_proj_d(x)   # (B, T, 96)
        q_d  = self.q_proj_d(x)    # (B, T, 96)

        # 2. Uncompress content parts
        k_content = self.k_proj_u(kv_d).view(B, T, self.n_heads, self.content_hdim)  # (B,T,9,32)
        q_content = self.q_proj_u(q_d).view( B, T, self.n_heads, self.content_hdim)  # (B,T,9,32)
        v         = self.v_proj_u(kv_d).view(B, T, self.n_heads, self.head_dim)       # (B,T,9,64)

        # 3. Build positional (RoPE) parts
        k_rope = self.rope_k(x).view( B, T, self.n_heads, self.rope_hdim)   # (B,T,9,32)
        q_rope = self.rope_q(q_d).view(B, T, self.n_heads, self.rope_hdim)  # (B,T,9,32)

        # 4. Transpose to (B, n_heads, T, dim) for attention + RoPE
        k_content = k_content.transpose(1, 2)  # (B, 9, T, 32)
        q_content = q_content.transpose(1, 2)
        v         = v.transpose(1, 2)           # (B, 9, T, 64)
        k_rope    = k_rope.transpose(1, 2)      # (B, 9, T, 32)
        q_rope    = q_rope.transpose(1, 2)

        # 5. Apply RoPE to positional sub-vectors only
        k_rope = apply_rope(k_rope, cos, sin)
        q_rope = apply_rope(q_rope, cos, sin)

        # 6. Concatenate content + rope → full head_dim=64
        k = torch.cat([k_content, k_rope], dim=-1)  # (B, 9, T, 64)
        q = torch.cat([q_content, q_rope], dim=-1)  # (B, 9, T, 64)

        # 7. Scaled dot-product attention (Flash Attention path if available)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )  # (B, 9, T, 64)

        # 8. Reassemble and project: (B, T, 576) → (B, T, 768)
        y = y.transpose(1, 2).contiguous().view(B, T, self.attn_out_dim)
        return self.o_proj(y)


# =============================================================================
# Individual Expert (SwiGLU FFN)
#
# Each expert is an independent SwiGLU block.
# The gating mechanism (silu(gate) * up) lets each expert learn
# a different "specialisation" of the token space.
# =============================================================================

class DeepSeekExpertLayer(nn.Module):

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj   = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.down_proj.DEEPSEEK_SCALE_INIT = 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# =============================================================================
# DeepSeekMoE  —  Mixture of Experts with loss-FREE load balancing
#
# Two expert classes per layer:
#   • Shared experts  — always active; their output is always added.
#   • Routed experts  — top-k selected per token via a learned router.
#
# Router:
#   sigmoid (not softmax) → each expert scored independently.
#   top-k selected, scores renormalized to sum=1 before weighting.
#
# Loss-free load balancing:
#   A per-expert bias is maintained (not a gradient parameter).
#   After each training step it is updated without touching the loss:
#
#     target_load = 1 / num_routed_experts        (uniform ideal)
#     load_diff   = expert_load - target_load
#     update_rate = 0.1 * |load_diff|             (adaptive step size)
#     bias       -= update_rate * load_diff
#
#   Overloaded experts → bias decreases → fewer tokens next step.
#   Underloaded experts → bias increases → more tokens next step.
# =============================================================================

class DeepSeekMoE(nn.Module):

    def __init__(
            self,
            hidden_size: int,
            intermediate_size: int,
            num_experts: int,
            num_shared_experts: int,
            top_k: int,
    ):
        super().__init__()
        self.hidden_size        = hidden_size
        self.num_routed_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.top_k              = top_k

        # Shared experts — always active
        self.shared_experts = nn.ModuleList([
            DeepSeekExpertLayer(hidden_size, intermediate_size)
            for _ in range(num_shared_experts)
        ])

        # Routed experts — conditionally active
        self.routed_experts = nn.ModuleList([
            DeepSeekExpertLayer(hidden_size, intermediate_size)
            for _ in range(num_experts)
        ])

        # Router linear: hidden → num_experts logits
        self.router = nn.Linear(hidden_size, num_experts, bias=False)

        # Load-balancing bias — updated manually, never by the optimizer
        self.register_buffer("routing_bias", torch.zeros(num_experts), persistent=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape

        # ---- 1. Shared experts (always active) ----
        shared_out = sum(expert(x) for expert in self.shared_experts)
        if self.num_shared_experts > 1:
            shared_out = shared_out / self.num_shared_experts  # type: ignore[assignment]

        # ---- 2. Route tokens to top-k experts ----
        routing_logits = self.router(x) + self.routing_bias   # (B, T, num_experts)
        routing_probs  = torch.sigmoid(routing_logits)         # independent per expert
        scores, indices = torch.topk(routing_probs, self.top_k, dim=-1)
        scores = scores / scores.sum(dim=-1, keepdim=True)    # renormalize

        # ---- 3. Dispatch: flatten (B,T) → (B*T,) for mask-based dispatch ----
        x_flat      = x.view(B * T, self.hidden_size)
        scores_flat = scores.view(B * T, self.top_k)
        idx_flat    = indices.view(B * T, self.top_k)
        combined    = torch.zeros_like(x_flat)

        for k in range(self.top_k):
            expert_indices = idx_flat[:, k]       # (B*T,)
            expert_scores  = scores_flat[:, k:k+1]  # (B*T, 1)
            for i in range(self.num_routed_experts):
                mask = (expert_indices == i)
                if mask.any():
                    out = self.routed_experts[i](x_flat[mask])
                    combined[mask] += out * expert_scores[mask]

        # ---- 4. Combine shared + routed ----
        return shared_out + combined.view(B, T, self.hidden_size)

    def update_bias_terms(self, expert_load: torch.Tensor) -> None:
        """
        expert_load: (num_routed_experts,) — fraction of tokens routed to each expert.
        Call once per training step; operates on .data so gradients are untouched.
        """
        target_load = 1.0 / self.num_routed_experts
        load_diff   = expert_load - target_load
        update_rate = 0.1 * torch.abs(load_diff)
        self.routing_bias.data -= update_rate * load_diff


# =============================================================================
# MLP wrapper  —  thin shim so Block stays clean
# =============================================================================

class MLP(nn.Module):

    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.moe = DeepSeekMoE(
            hidden_size        = config.hidden_size,
            intermediate_size  = config.intermediate_size,
            num_experts        = config.num_experts,
            num_shared_experts = config.num_shared_experts,
            top_k              = config.top_k,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.moe(x)


# =============================================================================
# Transformer Block
#
# Pre-norm residual (same pattern as GPT-2 / SmolLM2, just with better parts):
#   x = x + MLA(RMSNorm(x))
#   x = x + MoE(RMSNorm(x))
# =============================================================================

class Block(nn.Module):

    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.input_layernorm          = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn                = MultiHeadLatentAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp                      = MLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


# =============================================================================
# DeepSeek  —  Top-level model
# =============================================================================

class DeepSeek(nn.Module):

    def __init__(self, config: DeepSeekConfig):
        super().__init__()
        self.config = config

        self.model = nn.ModuleDict(dict(
            embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size),
            layers       = nn.ModuleList([Block(config) for _ in range(config.num_hidden_layers)]),
            norm         = RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
        ))
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Weight tying: embed_tokens ↔ lm_head (saves ~144 MB in float32)
        if config.tie_word_embeddings:
            self.model.embed_tokens.weight = self.lm_head.weight

        # Precompute RoPE tables for rope_head_dim=32, not the full head_dim
        cos, sin = precompute_rope_freqs(
            head_dim    = config.rope_head_dim,          # 32
            max_seq_len = config.max_position_embeddings, # 2048
            rope_theta  = config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)  # (2048, 32)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = self.config.initializer_range  # 0.02
            if hasattr(module, "DEEPSEEK_SCALE_INIT"):
                # Residual branch projections (o_proj, down_proj) are scaled down
                # by 1/sqrt(2 × num_layers) to keep the residual stream variance stable
                # as depth increases.
                std *= (2 * self.config.num_hidden_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(
            self,
            idx: torch.Tensor,
            targets: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.size()
        assert T <= self.config.max_position_embeddings, \
            f"Sequence length {T} exceeds max {self.config.max_position_embeddings}"

        x   = self.model.embed_tokens(idx)  # (B, T, 768)
        cos = self.rope_cos[:T]             # (T, 32)
        sin = self.rope_sin[:T]

        for block in self.model.layers:
            x = block(x, cos, sin)

        x      = self.model.norm(x)          # (B, T, 768)
        logits = self.lm_head(x)             # (B, T, 49152)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @staticmethod
    def _find_moe(block: nn.Module) -> DeepSeekMoE:
        """
        Return the DeepSeekMoE module inside either a raw Block or a wrapped block.

        This fixes failures such as:
            AttributeError: 'CheckpointedBlock' object has no attribute 'mlp'

        A raw Block exposes block.mlp.moe directly.  A checkpoint wrapper usually
        registers the original Block as a child module, so scanning block.modules()
        finds the nested DeepSeekMoE safely.
        """
        # Fast path for the normal, unwrapped Block class.
        if hasattr(block, "mlp") and hasattr(block.mlp, "moe"):
            moe = block.mlp.moe
            if isinstance(moe, DeepSeekMoE):
                return moe

        # Robust path for wrappers such as CheckpointedBlock.
        for module in block.modules():
            if isinstance(module, DeepSeekMoE):
                return module

        raise AttributeError(
            f"Could not find DeepSeekMoE inside {type(block).__name__}. "
            "If this block is wrapped, make sure the wrapped Block is registered "
            "as an nn.Module child, e.g. self.block = block."
        )

    def update_moe_bias_terms(self, input_ids: torch.Tensor) -> None:
        """
        Compute per-expert token load for every MoE layer and update routing biases.
        Call once per training step after optimizer.step().

        Works for both raw Block objects and checkpoint-wrapped blocks.
        """
        with torch.no_grad():
            # Use the embedding of the current batch as the routing input proxy.
            x = self.model.embed_tokens(input_ids)  # (B, T, hidden)
            B, T, _ = x.shape

            for block in self.model.layers:
                moe = self._find_moe(block)
                n = moe.num_routed_experts

                routing_logits = moe.router(x) + moe.routing_bias  # (B, T, n)
                routing_probs = torch.sigmoid(routing_logits)
                _, indices = torch.topk(routing_probs, moe.top_k, dim=-1)  # (B,T,top_k)

                expert_load = torch.zeros(n, device=input_ids.device)
                for k in range(moe.top_k):
                    for i in range(n):
                        expert_load[i] += (indices[..., k] == i).sum().float()

                expert_load /= (B * T * moe.top_k)  # normalize to fraction in [0,1]
                moe.update_bias_terms(expert_load)


# =============================================================================
# Sanity check — run with: python model.py
# =============================================================================

if __name__ == "__main__":
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"Using device: {device}\n")

    config = DeepSeekConfig()
    model  = DeepSeek(config).to(device)

    # ---- Parameter count ----
    total  = sum(p.numel() for p in model.parameters())
    tied   = config.vocab_size * config.hidden_size
    unique = total - tied
    print(f"Total params (with weight tying) : {total:>15,}")
    print(f"Unique params                    : {unique:>15,}")

    # ---- Config echo ----
    print(f"\nConfig:")
    print(f"  hidden_size            = {config.hidden_size}")
    print(f"  num_hidden_layers      = {config.num_hidden_layers}")
    print(f"  num_attention_heads    = {config.num_attention_heads}")
    print(f"  head_dim               = {config.head_dim}  (explicit)")
    print(f"  latent_dim             = {config.latent_dim}  (hidden // compression_ratio)")
    print(f"  rope_head_dim          = {config.rope_head_dim}")
    print(f"  content_head_dim       = {config.content_head_dim}")
    print(f"  attn_output_dim        = {config.attn_output_dim}  (n_heads × head_dim)")
    print(f"  intermediate_size      = {config.intermediate_size}")
    print(f"  max_position_embeddings= {config.max_position_embeddings}")
    print(f"  vocab_size             = {config.vocab_size}")
    print(f"  num_experts (routed)   = {config.num_experts}")
    print(f"  num_shared_experts     = {config.num_shared_experts}")
    print(f"  top_k                  = {config.top_k}")

    # ---- Weight shape verification ----
    sd = model.state_dict()
    print(f"\nLayer-0 weight shapes:")
    checks = [
        ("kv_proj_d", "model.layers.0.self_attn.kv_proj_d.weight", (96,  768)),
        ("q_proj_d ", "model.layers.0.self_attn.q_proj_d.weight",  (96,  768)),
        ("k_proj_u ", "model.layers.0.self_attn.k_proj_u.weight",  (288, 96)),
        ("q_proj_u ", "model.layers.0.self_attn.q_proj_u.weight",  (288, 96)),
        ("v_proj_u ", "model.layers.0.self_attn.v_proj_u.weight",  (576, 96)),
        ("rope_k   ", "model.layers.0.self_attn.rope_k.weight",    (288, 768)),
        ("rope_q   ", "model.layers.0.self_attn.rope_q.weight",    (288, 96)),
        ("o_proj   ", "model.layers.0.self_attn.o_proj.weight",    (768, 576)),
        ("router   ", "model.layers.0.mlp.moe.router.weight",      (8,   768)),
        ("r.bias   ", "model.layers.0.mlp.moe.routing_bias",       (8,)),
    ]
    all_ok = True
    for label, key, expected in checks:
        actual = tuple(sd[key].shape)
        status = "✓" if actual == expected else f"✗ expected {expected}"
        print(f"  {label}: {str(actual):<15}  {status}")
        if actual != expected:
            all_ok = False
    print(f"\n  All shapes correct: {all_ok}")

    # ---- Forward pass ----
    torch.manual_seed(42)
    B, T = 2, 16
    idx  = torch.randint(0, config.vocab_size, (B, T), device=device)
    tgt  = torch.randint(0, config.vocab_size, (B, T), device=device)
    logits, loss = model(idx, tgt)
    print(f"\nForward pass:  logits {logits.shape},  loss = {loss.item():.4f}")

    # ---- MoE bias update ----
    model.update_moe_bias_terms(idx)
    bias = model._find_moe(model.model.layers[0]).routing_bias
    print(f"MoE bias update OK — layer-0 routing_bias: {[f'{v:.5f}' for v in bias.tolist()]}")
