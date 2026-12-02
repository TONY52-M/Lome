"""Decoder-only Causal Transformer هجين Dense + MoE: RMSNorm + RoPE + GQA + SwiGLU + KV-cache.

- n_experts=0  => Dense بالكامل (متوافق مع النموذج الأصلي وأوزانه عند n_kv_heads == n_heads).
- forward(...) يرجع (logits, presents) كالأصل؛ مع return_aux=True يرجع (logits, presents, aux).
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .layers import Attention, RMSNorm, SwiGLU, rope_tables
from .moe import MoE, Router
from .params import count_params

__all__ = ["GPT", "ModelConfig", "Block"]


class Block(nn.Module):
    def __init__(self, cfg, layer_idx=0):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model, cfg.norm_eps), RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.is_moe = cfg.is_moe_layer(layer_idx)
        self.ffn = MoE(cfg) if self.is_moe else SwiGLU(cfg.d_model, cfg.ffn_hidden)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, past=None, use_cache=False, token_mask=None):
        a, present = self.attn(self.n1(x), cos, sin, past, use_cache)
        x = x + self.drop(a)
        h = self.n2(x)
        if self.is_moe:
            f, aux = self.ffn(h, token_mask)
        else:
            f, aux = self.ffn(h), None
        x = x + self.drop(f)
        return x, present, aux


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.grad_checkpointing = False
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok.weight
        cos, sin = self._build_rope()
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    # ---------------- RoPE ----------------
    def _build_rope(self, device=None):
        cfg = self.cfg
        inv, attn_factor = cfg.rope_params()
        cos, sin = rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta, inv, attn_factor)
        return (cos, sin) if device is None else (cos.to(device), sin.to(device))

    def _apply(self, fn, *args, **kwargs):
        """أي .to(dtype)/.half()/.bfloat16() كان يُقرِّب cos/sin إلى bf16/fp16 (خسارة دقة الموضع). نعيد بناءهما fp32."""
        out = super()._apply(fn, *args, **kwargs)
        self.cos, self.sin = self._build_rope(self.cos.device)
        return out

    # ---------------- التهيئة ----------------
    INIT_STD = 0.02

    def init_weights(self):
        """N(0, 0.02) لكل Linear/Embedding، وإسقاطات الرجوع للـ residual (attn.o و w2 في كل FFN/خبير)
        بـ 0.02/sqrt(2*n_layers) (GPT-2/Llama). نفس التوزيع ونفس ترتيب توليد الأرقام العشوائية كما في الأصل."""
        res_std = self.INIT_STD / math.sqrt(2 * self.cfg.n_layers)
        mods = list(self.modules())
        for m in mods:
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, self.INIT_STD)
        for m in mods:
            if isinstance(m, Attention):
                nn.init.normal_(m.o.weight, 0.0, res_std)
            elif isinstance(m, SwiGLU):
                nn.init.normal_(m.w2.weight, 0.0, res_std)
            elif isinstance(m, RMSNorm):
                nn.init.ones_(m.weight)
            elif isinstance(m, Router):
                nn.init.zeros_(m.balance_bias)

    # ---------------- معلومات ----------------
    @property
    def moe_layer_ids(self):
        return [i for i, b in enumerate(self.blocks) if b.is_moe]

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self):
        return count_params(self.cfg)["active"]

    def set_grad_checkpointing(self, flag=True):
        self.grad_checkpointing = bool(flag)

    def embed_tokens(self, idx):
        """للدمج المستقبلي مع الرؤية: حوّل ids إلى embeddings ثم مرّر inputs_embeds."""
        return self.tok(idx)

    # ---------------- Balance Bias ----------------
    def update_balance_bias(self, counts_per_moe_layer, rate=None):
        rate = self.cfg.router_bias_update_rate if rate is None else rate
        if rate <= 0:
            return
        for li, c in zip(self.moe_layer_ids, counts_per_moe_layer):
            self.blocks[li].ffn.router.update_balance_bias(c, rate)

    # ---------------- forward ----------------
    def forward(self, idx=None, past=None, start_pos=0, use_cache=False, last_only=False,
                token_mask=None, return_aux=False, inputs_embeds=None):
        x = self.tok(idx) if inputs_embeds is None else inputs_embeds
        B, T = x.shape[:2]
        assert start_pos + T <= self.cfg.max_seq_len, "sequence exceeds context window"
        x = self.drop(x)
        cos, sin = self.cos[start_pos:start_pos + T], self.sin[start_pos:start_pos + T]
        use_ckpt = self.grad_checkpointing and self.training and not use_cache and torch.is_grad_enabled()
        presents, lbs, zs, counts, probs = [], [], [], [], []
        for i, blk in enumerate(self.blocks):
            if use_ckpt:
                def fn(x_, blk=blk):
                    out, _, aux_ = blk(x_, cos, sin, None, False, token_mask)
                    return (out,) + (tuple(aux_) if aux_ is not None else ())
                res = checkpoint(fn, x, use_reentrant=False)
                x, pr, aux = res[0], None, (res[1:] if len(res) > 1 else None)
            else:
                x, pr, aux = blk(x, cos, sin, past[i] if past else None, use_cache, token_mask)
            presents.append(pr)
            if aux is not None:
                lbs.append(aux[0]); zs.append(aux[1]); counts.append(aux[2]); probs.append(aux[3])
        x = self.norm(x)
        if last_only:
            x = x[:, -1:]
        logits = self.head(x)
        pres = presents if use_cache else None
        if not return_aux:
            return logits, pres
        zero = torch.zeros((), device=x.device)
        aux = {
            "lb_loss": torch.stack(lbs).mean() if lbs else zero,
            "z_loss": torch.stack(zs).mean() if zs else zero,
            "expert_counts": counts,      # قائمة (E,) لكل طبقة MoE (بترتيب moe_layer_ids)
            "router_probs": probs,        # متوسط احتمالات الراوتر لكل خبير
        }
        return logits, pres, aux
