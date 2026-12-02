"""حساب المعاملات (الكلية/النشطة) وتقديرات الذاكرة والتكلفة الحسابية — بايثون خالص."""
from __future__ import annotations

from .config import ModelConfig


def count_params(cfg: ModelConfig) -> dict:
    d, V = cfg.d_model, cfg.vocab_size
    h, kv, hd = cfg.n_heads, cfg.kv_heads, cfg.head_dim
    E, k = cfg.n_experts, cfg.top_k
    embed = V * d
    head = 0 if cfg.tie_embeddings else V * d
    attn = d * (h + 2 * kv) * hd + h * hd * d
    norms = 2 * d
    dense_ffn = 3 * d * cfg.ffn_hidden
    n_moe = len(cfg.moe_layer_ids)
    n_dense = cfg.n_layers - n_moe
    router = d * E if E else 0
    expert = 3 * d * cfg.expert_hidden
    shared = 3 * d * cfg.shared_hidden
    dense_layer = norms + attn + dense_ffn
    moe_total = norms + attn + router + E * expert + shared
    moe_active = norms + attn + router + k * expert + shared
    body_total = n_dense * dense_layer + n_moe * moe_total + d      # + RMSNorm النهائي
    body_active = n_dense * dense_layer + n_moe * moe_active + d
    return {
        "total": embed + head + body_total,
        "active": embed + head + body_active,
        "total_non_embedding": body_total,
        "active_non_embedding": body_active,
        "embedding": embed + head,
        "attention_per_layer": attn,
        "dense_ffn_per_layer": dense_ffn,
        "expert": expert,
        "shared_per_layer": shared,
        "router_per_layer": router,
        "n_dense_layers": n_dense,
        "n_moe_layers": n_moe,
        "sparsity": (body_active / body_total) if body_total else 1.0,
    }


def flops_per_token(cfg: ModelConfig, seq_len=None) -> dict:
    """FLOPs لكل توكن. forward = 2*N_active(+رأس اللغة) + attention سببي (متوسط T/2)؛ train = 3×forward."""
    p = count_params(cfg)
    T = seq_len or cfg.max_seq_len
    matmul_params = p["active_non_embedding"] + cfg.vocab_size * cfg.d_model
    attn = 2 * T * cfg.n_heads * cfg.head_dim * cfg.n_layers
    fwd = 2 * matmul_params + attn
    return {"forward": fwd, "train": 3 * fwd}


def memory_estimate(cfg: ModelConfig, batch_size=8, seq_len=None, grad_checkpointing=False) -> dict:
    """تقدير تقريبي بالبايت. تدريب: أوزان fp32 + تدرجات + AdamW + autocast bf16."""
    p = count_params(cfg)
    T = seq_len or cfg.max_seq_len
    d, V = cfg.d_model, cfg.vocab_size
    h, kv, hd = cfg.n_heads, cfg.kv_heads, cfg.head_dim
    n = p["total"]
    weights, grads, adam, amp_cache = 4 * n, 4 * n, 8 * n, 2 * n
    attn_el = 2 * d + (h + 2 * kv) * hd + h * hd + d
    dense_el = attn_el + 3 * cfg.ffn_hidden + d
    moe_el = attn_el + cfg.top_k * 3 * cfg.expert_hidden + 3 * cfg.shared_hidden + d + cfg.n_experts
    layer_el = [moe_el if cfg.is_moe_layer(i) else dense_el for i in range(cfg.n_layers)]
    tokens = batch_size * T
    if grad_checkpointing:
        act = tokens * 2 * (cfg.n_layers * d + max(layer_el))
    else:
        act = tokens * 2 * sum(layer_el)
    logits = tokens * V * 10          # bf16 logits + fp32 CE + grad
    train_total = weights + grads + adam + amp_cache + act + logits
    return {
        "weights_fp32": weights, "grads": grads, "optimizer": adam, "amp_cache": amp_cache,
        "activations": act, "logits": logits, "train_total": train_total,
        "inference_bf16_weights": 2 * n, "inference_int8_weights": n,
        "kv_cache_per_seq_bf16": 2 * cfg.n_layers * kv * hd * T * 2,
    }


def cost_estimate(cfg: ModelConfig, tokens=None, seq_len=None, gpu_tflops=312.0, mfu=0.35,
                  usd_per_gpu_hour=2.0) -> dict:
    """tokens الافتراضي = 20 × المعاملات النشطة (قاعدة Chinchilla التقريبية)."""
    p = count_params(cfg)
    tokens = tokens or 20 * p["active"]
    total = flops_per_token(cfg, seq_len)["train"] * tokens
    hours = total / (gpu_tflops * 1e12 * mfu) / 3600
    return {"tokens": tokens, "train_flops": total, "gpu_hours": hours, "usd": hours * usd_per_gpu_hour,
            "assumptions": f"{gpu_tflops:.0f} TFLOPs peak, MFU {mfu:.0%}, ${usd_per_gpu_hour}/GPU-h"}


def human(n, unit=""):
    sp = " " if unit else ""
    for s, v in (("E", 1e18), ("P", 1e15), ("T", 1e12), ("G" if unit else "B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= v:
            return f"{n / v:.2f}{sp}{s}{unit}"
    return f"{n:.0f}{sp}{unit}"


def gib(b):
    return f"{b / 2**30:.2f} GiB"
