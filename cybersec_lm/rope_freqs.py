"""حساب ترددات RoPE وخيارات تمديد السياق — بايثون خالص (بدون torch) لسهولة التحقق منه.

الأنماط (rope_scaling):
  none   : RoPE القياسي theta^(-2i/d)  (السلوك الأصلي بالضبط).
  linear : Position Interpolation  -> inv_freq / factor  (Chen et al. 2023).
  ntk    : NTK-aware (ثابت) -> theta' = theta * factor^(d/(d-2))  (bloc97).
  yarn   : YaRN "NTK-by-parts" + معامل انتباه mscale = 0.1*ln(factor)+1  (Peng et al. 2023).
  llama3 : مخطط Llama 3.1 (تقسيم الترددات إلى عالي/متوسط/منخفض بتنعيم خطي).

المعاملات تتبع تعريفات الأوراق/تطبيقات HF المعروفة؛ التحقق العددي في tests/test_rope_freqs.py.
"""
from __future__ import annotations

import math

ROPE_SCALING_TYPES = ("none", "linear", "ntk", "yarn", "llama3")


def base_inv_freq(head_dim: int, theta: float) -> list:
    """inv_freq_i = theta ** (-2i/head_dim) ,  i = 0 .. head_dim/2 - 1."""
    return [theta ** (-(2.0 * i) / head_dim) for i in range(head_dim // 2)]


def resolve_original_len(max_len: int, factor: float, original_max_len: int = 0) -> int:
    """طول السياق الأصلي قبل التمديد. 0 => max_len / factor."""
    if original_max_len and original_max_len > 0:
        return int(original_max_len)
    return max(1, int(round(max_len / max(factor, 1.0))))


def _yarn_correction_dim(num_rotations: float, dim: int, base: float, max_pos: int) -> float:
    return dim * math.log(max_pos / (num_rotations * 2.0 * math.pi)) / (2.0 * math.log(base))


def _yarn_correction_range(beta_fast, beta_slow, dim, base, max_pos):
    low = math.floor(_yarn_correction_dim(beta_fast, dim, base, max_pos))
    high = math.ceil(_yarn_correction_dim(beta_slow, dim, base, max_pos))
    return max(low, 0), min(high, dim - 1)


def rope_attention_factor(scaling: str = "none", factor: float = 1.0, attn_factor: float = 0.0) -> float:
    """معامل يُضرب في cos/sin (فيتضاعف أثره مرتين على q·k). YaRN فقط؛ غير ذلك = 1."""
    if scaling != "yarn":
        return 1.0
    if attn_factor and attn_factor > 0:
        return float(attn_factor)
    return 1.0 if factor <= 1.0 else 0.1 * math.log(factor) + 1.0


def compute_rope_inv_freq(head_dim: int, theta: float, scaling: str = "none", factor: float = 1.0,
                          max_len: int = 0, original_max_len: int = 0,
                          low_freq_factor: float = 1.0, high_freq_factor: float = 4.0,
                          beta_fast: float = 32.0, beta_slow: float = 1.0) -> list:
    """يرجع قائمة inv_freq بطول head_dim/2 (double)."""
    if scaling not in ROPE_SCALING_TYPES:
        raise ValueError(f"rope_scaling must be one of {ROPE_SCALING_TYPES}, got {scaling!r}")
    if scaling == "ntk":
        theta = theta * factor ** (head_dim / (head_dim - 2))
    inv = base_inv_freq(head_dim, theta)
    if scaling in ("none", "ntk"):
        return inv
    if scaling == "linear":
        return [f / factor for f in inv]

    old = resolve_original_len(max_len, factor, original_max_len)
    if scaling == "llama3":
        low_wl, high_wl = old / low_freq_factor, old / high_freq_factor
        out = []
        for f in inv:
            wl = 2.0 * math.pi / f
            if wl < high_wl:                       # ترددات عالية: بلا تغيير
                out.append(f)
            elif wl > low_wl:                      # ترددات منخفضة: تُقسَّم على factor
                out.append(f / factor)
            else:                                  # متوسطة: تنعيم خطي بين الحالتين
                s = (old / wl - low_freq_factor) / (high_freq_factor - low_freq_factor)
                out.append((1.0 - s) * f / factor + s * f)
        return out

    # yarn  (theta الأصلي هو المستخدم في حساب نطاق التصحيح، كما في التعريف الأصلي)
    low, high = _yarn_correction_range(beta_fast, beta_slow, head_dim, theta, old)
    if low == high:
        high += 0.001
    out = []
    for i, f in enumerate(inv):
        ramp = min(max((i - low) / (high - low), 0.0), 1.0)   # 0 => ترددات عالية (بلا تغيير) ، 1 => interpolation
        out.append((f / factor) * ramp + f * (1.0 - ramp))
    return out
