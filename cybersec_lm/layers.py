"""الطبقات الأساسية: RMSNorm + RoPE + GQA Attention (مع KV-cache) + SwiGLU."""
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope_freqs import compute_rope_inv_freq

# enable_gqa في scaled_dot_product_attention متاح من torch 2.5: يتجنب نسخ K/V (repeat_interleave) في الذاكرة.
# يمكن تعطيله يدويًا (layers.NATIVE_GQA = False) للمقارنة أو للتوافق.
_TORCH_VER = tuple(int(v) for v in re.findall(r"\d+", torch.__version__.split("+")[0])[:2])
NATIVE_GQA = _TORCH_VER >= (2, 5)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


def rope_tables(head_dim, max_len, theta, inv_freq=None, attn_factor=1.0):
    """جداول cos/sin بشكل (max_len, head_dim/2) وبدقة fp32 (تُحسب بـ float64 ثم تُحوَّل: يهم عند السياقات الطويلة).

    inv_freq: قائمة/Tensor اختيارية من rope_freqs.compute_rope_inv_freq (تمديد السياق). None => RoPE القياسي.
    attn_factor: يُضرب في cos/sin (YaRN mscale)؛ 1.0 => بلا أثر.
    """
    if inv_freq is None:
        inv_freq = compute_rope_inv_freq(head_dim, theta)
    inv = torch.as_tensor(inv_freq, dtype=torch.float64)
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float64), inv)  # (T, hd/2)
    return (freqs.cos() * attn_factor).float(), (freqs.sin() * attn_factor).float()


def apply_rope(x, cos, sin):  # x: (B, H, T, hd)
    xf = x.float()
    x1, x2 = xf[..., 0::2], xf[..., 1::2]
    cos, sin = cos[None, None], sin[None, None]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.type_as(x)


class Attention(nn.Module):
    """Grouped-Query Attention. qkv مدمجة بنفس تخطيط الأصل: عند n_kv_heads == n_heads تتطابق الأوزان مع النموذج القديم."""

    def __init__(self, cfg):
        super().__init__()
        self.h, self.kv, self.hd = cfg.n_heads, cfg.kv_heads, cfg.head_dim
        self.rep = self.h // self.kv
        self.qkv = nn.Linear(cfg.d_model, (self.h + 2 * self.kv) * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)
        self.p = cfg.dropout

    def forward(self, x, cos, sin, past=None, use_cache=False):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split([self.h * self.hd, self.kv * self.hd, self.kv * self.hd], dim=-1)
        q = q.reshape(B, T, self.h, self.hd).transpose(1, 2)
        k = k.reshape(B, T, self.kv, self.hd).transpose(1, 2)
        v = v.reshape(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        present = (k, v) if use_cache else None      # الكاش يخزّن kv_heads فقط (أصغر مع GQA)
        kw = {}
        if self.rep > 1:
            if NATIVE_GQA:                           # نفس ترتيب repeat_interleave: رأس q رقم i يقرأ kv رقم i // rep
                kw["enable_gqa"] = True
            else:
                k = k.repeat_interleave(self.rep, dim=1)
                v = v.repeat_interleave(self.rep, dim=1)
        drop = self.p if self.training else 0.0
        if past is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop, **kw)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, **kw)
        else:  # إضافة عدة توكنز فوق كاش موجود
            S = k.shape[2]
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, **kw)
        y = y.transpose(1, 2).reshape(B, T, -1)
        return self.o(y), present


class SwiGLU(nn.Module):
    def __init__(self, d_model, hidden):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)  # gate
        self.w3 = nn.Linear(d_model, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, d_model, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
