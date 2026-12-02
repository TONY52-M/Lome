"""اختبارات مرجعية (Reference) لمكونات المعمارية: كل مكوّن يُقارن بتطبيق ساذج/مستقل أو بتعريف رياضي معروف.

  - RMSNorm        : مقابل float64 (و torch.nn.RMSNorm إن توفر)
  - RoPE           : مقابل تطبيق Meta-Llama الأصلي (أعداد مركبة) ومقابل rotate_half في HF (حتى تبديل الأبعاد)
  - Attention/GQA  : مقابل حلقة لكل رأس (softmax(QK^T/sqrt(d)) V) مع قناع سببي، بمساري GQA (الأصلي و repeat)
  - KV-cache       : prefill مقسّم + إضافة عدة توكنز == forward كامل
  - MoE / Router   : مقابل حلقة لكل توكن/خبير، وصيغ lb-loss و z-loss
  - التهيئة        : التوزيعات المتوقعة + تطابق تام (bit-identical) مع التنفيذ القديم + الخسارة الابتدائية ≈ ln(V)
  - التدرجات       : نهائية ومتدفقة لكل المعاملات
"""
import copy
import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from cybersec_lm import layers  # noqa: E402
from cybersec_lm.config import ModelConfig  # noqa: E402
from cybersec_lm.layers import Attention, RMSNorm, SwiGLU, apply_rope, rope_tables  # noqa: E402
from cybersec_lm.model import GPT  # noqa: E402
from cybersec_lm.moe import MoE, Router  # noqa: E402


def cfg_(**kw):
    base = dict(vocab_size=100, d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=128,
                max_seq_len=64, n_experts=4, top_k=2, moe_ffn_hidden=64, n_shared_experts=1,
                first_dense_layers=1)
    base.update(kw)
    return ModelConfig(**base).validate()


def close(a, b, atol=1e-4, rtol=1e-4):
    return torch.allclose(a, b, atol=atol, rtol=rtol)


def needs_native_gqa():
    if layers._TORCH_VER < (2, 5):
        pytest.skip("enable_gqa requires torch>=2.5")


# ============================ RMSNorm ============================
def test_rmsnorm_matches_float64_reference():
    torch.manual_seed(0)
    n = RMSNorm(32, 1e-6)
    n.weight.data.normal_()
    x = torch.randn(3, 5, 32) * 3
    xd = x.double()
    ref = xd / torch.sqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6) * n.weight.double()
    assert close(n(x).double(), ref, 1e-5, 1e-5)
    if hasattr(nn, "RMSNorm"):
        t = nn.RMSNorm(32, eps=1e-6)
        t.weight.data.copy_(n.weight.data)
        assert close(n(x), t(x), 1e-5, 1e-5)


# ============================ RoPE ============================
def rope_complex_ref(x, cos, sin):
    """تطبيق Meta-Llama الأصلي: ضرب أعداد مركبة على أزواج متجاورة (x[2i], x[2i+1])."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2).contiguous())
    fc = torch.complex(cos, sin)[None, None]
    return torch.view_as_real(xc * fc).flatten(-2)


def test_rope_tables_match_closed_form():
    hd, T, theta = 16, 40, 10000.0
    cos, sin = rope_tables(hd, T, theta)
    assert cos.dtype == torch.float32 and cos.shape == (T, hd // 2)
    for pos in (0, 1, 7, 39):
        for i in range(hd // 2):
            ang = pos * theta ** (-2.0 * i / hd)
            assert abs(cos[pos, i].item() - math.cos(ang)) < 2e-6
            assert abs(sin[pos, i].item() - math.sin(ang)) < 2e-6


def test_rope_tables_standard_matches_legacy_fp32_formula():
    hd, T, theta = 32, 128, 10000.0
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    freqs = torch.outer(torch.arange(T).float(), inv)
    cos, sin = rope_tables(hd, T, theta)
    # الصيغة القديمة نفسها تراكم خطأ fp32 ~1e-5 عند مواضع ~100، لذا التسامح 1e-4
    assert close(cos, freqs.cos(), 1e-4, 0) and close(sin, freqs.sin(), 1e-4, 0)


def test_apply_rope_matches_complex_reference():
    torch.manual_seed(1)
    x = torch.randn(2, 3, 11, 16)
    cos, sin = rope_tables(16, 11, 10000.0)
    assert close(apply_rope(x, cos, sin), rope_complex_ref(x, cos, sin), 1e-5, 1e-5)


def test_apply_rope_equals_hf_rotate_half_up_to_permutation():
    torch.manual_seed(2)
    hd = 16
    x = torch.randn(1, 2, 10, hd)
    cos, sin = rope_tables(hd, 10, 10000.0)
    perm = torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])
    xp = x[..., perm]
    cf, sf = torch.cat([cos, cos], -1)[None, None], torch.cat([sin, sin], -1)[None, None]
    rot = torch.cat([-xp[..., hd // 2:], xp[..., :hd // 2]], -1)
    hf = xp * cf + rot * sf
    assert close(apply_rope(x, cos, sin)[..., perm], hf, 1e-5, 1e-5)


def test_rope_scores_depend_only_on_relative_position():
    torch.manual_seed(3)
    hd = 16
    cos, sin = rope_tables(hd, 64, 10000.0)
    q, k = torch.randn(1, 1, 1, hd), torch.randn(1, 1, 1, hd)

    def score(m, n):
        return (apply_rope(q, cos[m:m + 1], sin[m:m + 1]) * apply_rope(k, cos[n:n + 1], sin[n:n + 1])).sum()

    assert close(score(5, 2), score(30, 27), 1e-4, 1e-4)
    assert close(score(9, 9), (q * k).sum(), 1e-4, 1e-4)


def test_rope_scaling_modes_build_expected_tables():
    c = cfg_(max_seq_len=128, rope_scaling="linear", rope_scaling_factor=4.0)
    m = GPT(c)
    hd, theta = c.head_dim, c.rope_theta
    for pos in (0, 5, 100):
        for i in (0, 3, hd // 2 - 1):
            ang = pos * theta ** (-2.0 * i / hd) / 4.0
            assert abs(m.cos[pos, i].item() - math.cos(ang)) < 2e-6
    y = cfg_(max_seq_len=128, rope_scaling="yarn", rope_scaling_factor=4.0, rope_original_max_seq_len=32)
    my = GPT(y)
    assert abs(my.cos[0, 0].item() - (0.1 * math.log(4.0) + 1.0)) < 1e-6      # cos(0) * mscale
    assert torch.isfinite(my(torch.randint(0, 100, (1, 16)))[0]).all()


def test_context_extension_keeps_state_dict_compatible():
    base = GPT(cfg_(max_seq_len=64))
    ext = GPT(cfg_(max_seq_len=256, rope_scaling="yarn", rope_scaling_factor=4.0, rope_original_max_seq_len=64))
    ext.load_state_dict(base.state_dict(), strict=True)       # جداول RoPE غير persistent => لا مفاتيح إضافية
    assert ext.cos.shape[0] == 256


def test_model_to_bf16_keeps_rope_tables_fp32():
    m = GPT(cfg_())
    ref_cos, ref_sin = m.cos.clone(), m.sin.clone()
    m = m.to(torch.bfloat16)
    assert m.tok.weight.dtype == torch.bfloat16
    assert m.cos.dtype == torch.float32 and torch.equal(m.cos, ref_cos) and torch.equal(m.sin, ref_sin)
    m.eval()
    with torch.no_grad():
        logits, _ = m(torch.randint(0, 100, (1, 8)))
    assert torch.isfinite(logits.float()).all()


# ============================ Attention / GQA ============================
def naive_attention(attn, x, cos, sin):
    B, T, _ = x.shape
    h, kv, hd = attn.h, attn.kv, attn.hd
    rep = h // kv
    q, k, v = (x @ attn.qkv.weight.t()).split([h * hd, kv * hd, kv * hd], dim=-1)
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    outs = []
    for head in range(h):
        g = head // rep                                    # رأس q رقم i يقرأ kv رقم i // rep
        qh = rope_complex_ref(q[..., head * hd:(head + 1) * hd].reshape(B, 1, T, hd), cos, sin)[:, 0]
        kh = rope_complex_ref(k[..., g * hd:(g + 1) * hd].reshape(B, 1, T, hd), cos, sin)[:, 0]
        vh = v[..., g * hd:(g + 1) * hd]
        s = (qh @ kh.transpose(1, 2) / math.sqrt(hd)).masked_fill(mask, float("-inf"))
        outs.append(torch.softmax(s, -1) @ vh)
    return torch.cat(outs, -1) @ attn.o.weight.t()


@pytest.mark.parametrize("kv", [4, 2, 1])
@pytest.mark.parametrize("native", [False, True])
def test_attention_matches_naive_reference(kv, native, monkeypatch):
    if native:
        needs_native_gqa()
    monkeypatch.setattr(layers, "NATIVE_GQA", native)
    torch.manual_seed(4)
    c = cfg_(n_kv_heads=kv)
    attn = Attention(c)
    for p in attn.parameters():
        p.data.normal_(0, 0.2)
    x = torch.randn(2, 9, 64)
    cos, sin = rope_tables(c.head_dim, 9, c.rope_theta)
    y, _ = attn(x, cos, sin)
    assert close(y, naive_attention(attn, x, cos, sin), 1e-4, 1e-4)


def test_gqa_native_and_repeat_paths_agree(monkeypatch):
    needs_native_gqa()
    torch.manual_seed(5)
    m = GPT(cfg_()).eval()
    x = torch.randint(0, 100, (2, 12))
    with torch.no_grad():
        monkeypatch.setattr(layers, "NATIVE_GQA", True)
        a, _ = m(x)
        monkeypatch.setattr(layers, "NATIVE_GQA", False)
        b, _ = m(x)
    assert close(a, b, 1e-5, 1e-5)


def test_causality_future_tokens_do_not_affect_past():
    torch.manual_seed(6)
    m = GPT(cfg_()).eval()
    x = torch.randint(0, 100, (1, 16))
    x2 = x.clone()
    x2[:, 10:] = (x2[:, 10:] + 1) % 100
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(x2)
    assert close(a[:, :10], b[:, :10], 1e-5, 1e-5)


def test_chunked_prefill_and_multi_token_append_match_full_forward():
    torch.manual_seed(7)
    m = GPT(cfg_()).eval()
    x = torch.randint(0, 100, (1, 20))
    with torch.no_grad():
        full, _ = m(x)
        _, past = m(x[:, :7], use_cache=True)
        outs, pos = [], 7
        for a, b in ((7, 12), (12, 13), (13, 20)):          # يشمل chunk بطول 1 وأطوال أكبر من 1 فوق كاش موجود
            out, past = m(x[:, a:b], past=past, start_pos=pos, use_cache=True)
            outs.append(out)
            pos = b
    assert close(torch.cat(outs, 1), full[:, 7:], 1e-4, 1e-4)


def test_kv_cache_stores_only_kv_heads():
    m = GPT(cfg_(n_kv_heads=2)).eval()
    with torch.no_grad():
        _, past = m(torch.randint(0, 100, (1, 5)), use_cache=True)
    assert past[0][0].shape == (1, 2, 5, m.cfg.head_dim)


# ============================ SwiGLU ============================
def test_swiglu_matches_formula():
    torch.manual_seed(8)
    f = SwiGLU(16, 24)
    x = torch.randn(3, 16)
    ref = (F.silu(x @ f.w1.weight.t()) * (x @ f.w3.weight.t())) @ f.w2.weight.t()
    assert close(f(x), ref, 1e-5, 1e-5)


# ============================ MoE / Router ============================
def moe_reference(moe, x):
    """حلقة لكل توكن ولكل خبير مختار (تنفيذ مرجعي ساذج لنفس التعريف)."""
    B, T, D = x.shape
    xf = x.reshape(-1, D)
    probs = (xf @ moe.router.gate.weight.t()).softmax(-1)
    sel = (probs + moe.router.balance_bias).topk(moe.k, -1).indices
    w = probs.gather(-1, sel)
    if moe.router.norm_topk:
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
    out = torch.zeros_like(xf)
    for n in range(xf.shape[0]):
        for j in range(moe.k):
            out[n] += w[n, j] * moe.experts[int(sel[n, j])](xf[n:n + 1])[0]
    if moe.shared is not None:
        out = out + moe.shared(xf)
    return out.view(B, T, D)


@pytest.mark.parametrize("top_k", [1, 2, 3])
@pytest.mark.parametrize("n_shared", [0, 1])
@pytest.mark.parametrize("norm_topk", [True, False])
def test_moe_matches_per_token_reference(top_k, n_shared, norm_topk):
    torch.manual_seed(9)
    c = cfg_(top_k=top_k, n_shared_experts=n_shared, norm_topk_prob=norm_topk)
    moe = MoE(c)
    for p in moe.parameters():
        p.data.normal_(0, 0.1)
    moe.router.balance_bias.copy_(torch.randn(c.n_experts) * 0.05)
    x = torch.randn(2, 7, 64)
    with torch.no_grad():
        got, _ = moe(x)
        assert close(got, moe_reference(moe, x), 1e-4, 1e-4)
        again, _ = moe(x)
        assert torch.equal(got, again)                       # حتمي (ترتيب مستقر)


def test_moe_with_identical_experts_equals_single_expert():
    torch.manual_seed(10)
    c = cfg_(n_shared_experts=0, top_k=2)
    moe = MoE(c)
    for e in moe.experts[1:]:
        e.load_state_dict(moe.experts[0].state_dict())
    x = torch.randn(2, 6, 64)
    with torch.no_grad():
        got, _ = moe(x)
        ref = moe.experts[0](x.reshape(-1, 64)).view(2, 6, 64)
    assert close(got, ref, 1e-5, 1e-5)                        # الأوزان تجمع 1 => نفس مخرج الخبير


def test_router_outputs_and_losses_match_definitions():
    torch.manual_seed(11)
    c = cfg_(n_experts=8, top_k=3)
    r = Router(c)
    r.gate.weight.data.normal_(0, 0.5)
    x = torch.randn(50, 64)
    idx, w, lb, z, counts, P = r(x)
    logits = x @ r.gate.weight.t()
    probs = logits.softmax(-1)
    assert idx.shape == (50, 3) and torch.allclose(w.sum(-1), torch.ones(50), atol=1e-6)
    assert float(counts.sum()) == 50 * 3
    f = torch.bincount(idx.reshape(-1), minlength=8).float() / (50 * 3)
    assert close(lb, 8 * (f * probs.mean(0)).sum(), 1e-5, 1e-5)
    assert close(z, torch.logsumexp(logits, -1).pow(2).mean(), 1e-4, 1e-5)
    assert close(P, probs.mean(0), 1e-6, 1e-5)


def test_router_token_mask_excludes_padding_from_counts_and_losses():
    torch.manual_seed(12)
    c = cfg_(n_experts=4, top_k=2)
    r = Router(c)
    r.gate.weight.data.normal_(0, 0.5)
    x = torch.randn(10, 64)
    m = torch.tensor([1.] * 6 + [0.] * 4)
    _, _, lb, z, counts, P = r(x, m)
    _, _, lb_ref, z_ref, counts_ref, P_ref = r(x[:6])
    assert float(counts.sum()) == 6 * 2
    assert close(counts, counts_ref) and close(P, P_ref, 1e-6, 1e-5)
    assert close(lb, lb_ref, 1e-5, 1e-5) and close(z, z_ref, 1e-5, 1e-5)


def test_uniform_router_has_lb_loss_one():
    c = cfg_(n_experts=4, top_k=2)
    r = Router(c)
    r.gate.weight.data.zero_()
    _, _, lb, z, _, _ = r(torch.randn(16, 64))
    assert abs(float(lb) - 1.0) < 1e-6 and abs(float(z) - math.log(4) ** 2) < 1e-5


def test_balance_bias_changes_selection_but_not_mixing_weights():
    torch.manual_seed(13)
    c = cfg_(n_experts=4, top_k=2)
    r = Router(c)
    r.gate.weight.data.normal_(0, 0.5)
    r.balance_bias.copy_(torch.tensor([0., 0., 0., 100.]))     # الخبير 3 يُختار دائمًا
    x = torch.randn(20, 64)
    idx, w, *_ = r(x)
    assert (idx == 3).any(-1).all()
    probs = (x @ r.gate.weight.t()).softmax(-1)
    ref = probs.gather(-1, idx)
    ref = ref / ref.sum(-1, keepdim=True)
    assert close(w, ref, 1e-6, 1e-5)                           # الأوزان من الاحتمالات الأصلية بلا bias


# ============================ التهيئة ============================
def _legacy_init(model):
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)
    model.apply(_init)
    for n, p in model.named_parameters():
        if n.endswith("attn.o.weight") or n.endswith("w2.weight"):
            nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * model.cfg.n_layers))


def test_init_is_bit_identical_to_legacy_implementation():
    m = GPT(cfg_())
    legacy = copy.deepcopy(m)
    torch.manual_seed(5)
    m.init_weights()
    torch.manual_seed(5)
    _legacy_init(legacy)
    for (n, a), (_, b) in zip(m.named_parameters(), legacy.named_parameters()):
        assert torch.equal(a, b), n


def test_init_distributions():
    torch.manual_seed(0)
    c = cfg_(d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, ffn_hidden=256, moe_ffn_hidden=128,
             vocab_size=512, n_experts=4)
    m = GPT(c)
    res = 0.02 / math.sqrt(2 * c.n_layers)

    def s(w):
        return w.detach().std().item()

    assert abs(s(m.tok.weight) - 0.02) < 0.002
    assert m.head.weight is m.tok.weight
    for b in m.blocks:
        assert abs(s(b.attn.qkv.weight) - 0.02) < 0.002 and abs(s(b.attn.o.weight) - res) < 0.1 * res
    dense, moe = m.blocks[0].ffn, m.blocks[1].ffn
    assert abs(s(dense.w1.weight) - 0.02) < 0.002 and abs(s(dense.w2.weight) - res) < 0.1 * res
    for e in moe.experts:
        assert abs(s(e.w1.weight) - 0.02) < 0.003 and abs(s(e.w2.weight) - res) < 0.15 * res
    assert abs(s(moe.shared.w2.weight) - res) < 0.15 * res
    assert abs(s(moe.router.gate.weight) - 0.02) < 0.004
    assert torch.equal(m.norm.weight, torch.ones_like(m.norm.weight))
    assert float(moe.router.balance_bias.abs().sum()) == 0.0


def test_initial_loss_is_close_to_log_vocab():
    torch.manual_seed(0)
    m = GPT(cfg_()).eval()
    x, y = torch.randint(0, 100, (8, 32)), torch.randint(0, 100, (8, 32))
    with torch.no_grad():
        logits, _ = m(x)
    ce = F.cross_entropy(logits.view(-1, 100), y.view(-1)).item()
    assert abs(ce - math.log(100)) < 0.15


# ============================ التدرجات ============================
def test_gradients_are_finite_and_reach_every_parameter():
    torch.manual_seed(14)
    m = GPT(cfg_(n_experts=4, top_k=2))
    x, y = torch.randint(0, 100, (4, 32)), torch.randint(0, 100, (4, 32))
    logits, _, aux = m(x, return_aux=True)
    (F.cross_entropy(logits.view(-1, 100), y.view(-1)) + 0.01 * aux["lb_loss"] + 0.001 * aux["z_loss"]).backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, f"zero gradient: {n}"


def test_token_weighted_loss_sum_equals_full_batch_mean():
    pytest.importorskip("tokenizers")
    from cybersec_lm.trainer import loss_fn
    torch.manual_seed(15)
    V = 20
    l1, l2 = torch.randn(2, 6, V), torch.randn(3, 6, V)
    y1, y2 = torch.randint(0, V, (2, 6)), torch.randint(0, V, (3, 6))
    y1[0, :4] = -100
    y2[:, 2:] = -100                                          # أعداد توكنز هدف مختلفة بين الدفعات (حالة SFT)
    n = int((y1 != -100).sum() + (y2 != -100).sum())
    split = (loss_fn(l1, y1, 0.1, "sum") + loss_fn(l2, y2, 0.1, "sum")) / n
    full = loss_fn(torch.cat([l1, l2]), torch.cat([y1, y2]), 0.1)
    assert close(split, full, 1e-5, 1e-5)
    naive = (loss_fn(l1, y1, 0.1) + loss_fn(l2, y2, 0.1)) / 2   # السلوك القديم (متوسط متوسطات) يختلف
    assert not close(naive, full, 1e-6, 1e-6)
