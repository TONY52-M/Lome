"""اختبارات مرجعية لترددات RoPE وخيارات تمديد السياق (لا تحتاج torch).

المراجع هنا مكتوبة بصيغة numpy مُتجهة ومستقلة عن التنفيذ (حلقات بايثون)، ومبنية على التعريفات المنشورة:
  - linear: Position Interpolation (Chen et al., 2023)
  - ntk   : NTK-aware (bloc97): theta' = theta * s^(d/(d-2))
  - yarn  : Peng et al., 2023 (NTK-by-parts + mscale)، بنفس تعريف `_compute_yarn_parameters` في HF
  - llama3: نفس تعريف `_compute_llama3_parameters` في HF (Llama 3.1)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cybersec_lm.config import ModelConfig, list_presets, load_model_config  # noqa: E402
from cybersec_lm.rope_freqs import compute_rope_inv_freq, rope_attention_factor  # noqa: E402


def _legacy(dim, theta):
    return 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim))


def _yarn_ref(dim, base, factor, orig, beta_fast=32.0, beta_slow=1.0):
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (factor * pos_freqs)

    def corr_dim(n_rot):
        return dim * np.log(orig / (n_rot * 2 * np.pi)) / (2 * np.log(base))

    low = max(np.floor(corr_dim(beta_fast)), 0)
    high = min(np.ceil(corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0, 1)
    extrap_factor = 1 - ramp
    return interpolation * (1 - extrap_factor) + extrapolation * extrap_factor


def _llama3_ref(dim, theta, factor, low_f, high_f, old_len):
    inv = _legacy(dim, theta)
    low_wl, high_wl = old_len / low_f, old_len / high_f
    wl = 2 * np.pi / inv
    out = np.where(wl > low_wl, inv / factor, inv)
    smooth = (old_len / wl - low_f) / (high_f - low_f)
    smoothed = (1 - smooth) * out / factor + smooth * out
    medium = ~(wl < high_wl) & ~(wl > low_wl)
    return np.where(medium, smoothed, out)


def _close(a, b, tol=1e-12):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.allclose(a, b, rtol=tol, atol=0.0)


def test_none_is_standard_rope():
    for dim, theta in [(16, 10000.0), (64, 10000.0), (128, 500000.0)]:
        assert _close(compute_rope_inv_freq(dim, theta), _legacy(dim, theta))


def test_linear_scaling():
    for f in (1.0, 2.0, 8.0):
        assert _close(compute_rope_inv_freq(64, 10000.0, "linear", f), _legacy(64, 10000.0) / f)


def test_ntk_scaling():
    for dim, f in [(64, 4.0), (128, 8.0)]:
        theta2 = 10000.0 * f ** (dim / (dim - 2))
        assert _close(compute_rope_inv_freq(dim, 10000.0, "ntk", f), _legacy(dim, theta2))
        # أعلى تردد (i=0) لا يتغير، وأخفض تردد يتباطأ بحوالي factor
        got = compute_rope_inv_freq(dim, 10000.0, "ntk", f)
        base = _legacy(dim, 10000.0)
        assert _close(got[0], base[0]) and 0.5 * f < base[-1] / got[-1] <= f * 1.0001


def test_yarn_matches_reference():
    cases = [(64, 10000.0, 4.0, 1024), (128, 10000.0, 8.0, 2048), (128, 500000.0, 4.0, 4096),
             (32, 10000.0, 2.0, 512), (64, 10000.0, 16.0, 2048)]
    for dim, base, f, orig in cases:
        got = compute_rope_inv_freq(dim, base, "yarn", f, max_len=int(orig * f), original_max_len=orig)
        assert _close(got, _yarn_ref(dim, base, f, orig)), (dim, base, f, orig)
        # original_max_len=0 => max_len/factor
        got2 = compute_rope_inv_freq(dim, base, "yarn", f, max_len=int(orig * f))
        assert _close(got2, got)


def test_yarn_custom_betas_match_reference():
    got = compute_rope_inv_freq(64, 10000.0, "yarn", 4.0, 4096, 1024, beta_fast=16.0, beta_slow=2.0)
    assert _close(got, _yarn_ref(64, 10000.0, 4.0, 1024, 16.0, 2.0))


def test_yarn_endpoints_and_monotonic():
    dim, f, orig = 128, 8.0, 2048
    inv = np.array(compute_rope_inv_freq(dim, 10000.0, "yarn", f, orig * 8, orig))
    base = _legacy(dim, 10000.0)
    assert np.isclose(inv[0], base[0])                 # أعلى تردد: بلا تغيير (extrapolation)
    assert np.isclose(inv[-1], base[-1] / f)           # أخفض تردد: interpolation كامل
    assert np.all(np.diff(inv) < 0)                    # يبقى متناقصًا تمامًا


def test_llama3_matches_reference_and_regions():
    # قيم Llama 3.1: head_dim=128, theta=500000, factor=8, low=1, high=4, original=8192
    got = np.array(compute_rope_inv_freq(128, 500000.0, "llama3", 8.0, 131072, 8192, 1.0, 4.0))
    ref = _llama3_ref(128, 500000.0, 8.0, 1.0, 4.0, 8192)
    assert _close(got, ref)
    base = _legacy(128, 500000.0)
    wl = 2 * np.pi / base
    assert _close(got[wl < 8192 / 4.0], base[wl < 8192 / 4.0])                        # عالية: ثابتة
    assert _close(got[wl > 8192 / 1.0], base[wl > 8192 / 1.0] / 8.0)                  # منخفضة: / factor
    mid = (wl >= 8192 / 4.0) & (wl <= 8192 / 1.0)
    assert mid.any() and np.all(got[mid] <= base[mid] + 1e-18) and np.all(got[mid] >= base[mid] / 8.0 - 1e-18)


def test_llama3_other_params_and_derived_original_len():
    got = compute_rope_inv_freq(64, 10000.0, "llama3", 4.0, 4096, 0, 1.0, 4.0)      # original = 4096/4 = 1024
    assert _close(got, _llama3_ref(64, 10000.0, 4.0, 1.0, 4.0, 1024))


def test_factor_one_is_identity_for_all_modes():
    base = _legacy(64, 10000.0)
    for mode in ("none", "linear", "ntk", "yarn", "llama3"):
        got = compute_rope_inv_freq(64, 10000.0, mode, 1.0, 1024, 1024)
        assert _close(got, base), mode


def test_attention_factor():
    assert rope_attention_factor("none", 8.0) == 1.0
    assert rope_attention_factor("linear", 8.0) == 1.0
    assert rope_attention_factor("llama3", 8.0) == 1.0
    assert math.isclose(rope_attention_factor("yarn", 8.0), 0.1 * math.log(8.0) + 1.0)
    assert rope_attention_factor("yarn", 1.0) == 1.0
    assert rope_attention_factor("yarn", 8.0, attn_factor=1.25) == 1.25


def test_invalid_scaling_raises():
    try:
        compute_rope_inv_freq(64, 10000.0, "bogus", 2.0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# ------------------------- config -------------------------
def _expect_assert(**kw):
    try:
        ModelConfig(d_model=64, n_heads=4, **kw).validate()
    except AssertionError:
        return
    raise AssertionError(f"expected AssertionError for {kw}")


def test_config_defaults_keep_legacy_behavior():
    c = ModelConfig(d_model=64, n_heads=4)
    inv, attn = c.rope_params()
    assert attn == 1.0 and _close(inv, _legacy(16, 10000.0))


def test_old_checkpoint_config_dict_loads():
    old = ModelConfig(d_model=64, n_heads=4).to_dict()
    for k in [k for k in old if k.startswith("rope_") and k != "rope_theta"]:
        old.pop(k)
    c = ModelConfig.from_dict(old).validate()
    assert c.rope_scaling == "none" and c.rope_scaling_factor == 1.0


def test_config_validation_of_rope_fields():
    _expect_assert(rope_scaling="bogus")
    _expect_assert(rope_scaling="linear", rope_scaling_factor=0.5)
    _expect_assert(rope_scaling="yarn", rope_scaling_factor=4.0, max_seq_len=512, rope_original_max_seq_len=1024)
    _expect_assert(rope_scaling="llama3", rope_scaling_factor=4.0, rope_low_freq_factor=4.0, rope_high_freq_factor=1.0)
    _expect_assert(rope_scaling="yarn", rope_scaling_factor=4.0, rope_beta_fast=1.0, rope_beta_slow=32.0)
    _expect_assert(n_kv_heads=3)          # 4 % 3 != 0
    _expect_assert(rope_theta=0.0)
    ok = ModelConfig(d_model=64, n_heads=4, max_seq_len=4096, rope_scaling="yarn", rope_scaling_factor=4.0,
                     rope_original_max_seq_len=1024).validate()
    inv, attn = ok.rope_params()
    assert _close(inv, _yarn_ref(16, 10000.0, 4.0, 1024)) and math.isclose(attn, 0.1 * math.log(4.0) + 1.0)


def test_presets_still_load_and_use_standard_rope():
    for n in list_presets():
        cfg = load_model_config(n)
        assert cfg.rope_scaling == "none"
        inv, attn = cfg.rope_params()
        assert attn == 1.0 and _close(inv, _legacy(cfg.head_dim, cfg.rope_theta))


def test_replace_supports_context_extension_override():
    c = load_model_config("tiny_moe")
    e = c.replace(max_seq_len=2048, rope_scaling="yarn", rope_scaling_factor=4.0).validate()
    assert e.max_seq_len == 2048 and e.rope_scaling == "yarn" and e.d_model == c.d_model


if __name__ == "__main__":      # تشغيل بدون pytest
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    sys.exit(1 if fails else 0)
