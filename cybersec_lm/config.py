"""إعدادات النموذج (بايثون خالص بدون torch) + تحميل Presets من configs/model/*.yaml"""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from pathlib import Path

from .rope_freqs import ROPE_SCALING_TYPES, compute_rope_inv_freq, rope_attention_factor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CONFIG_DIR = PROJECT_ROOT / "configs" / "model"


@dataclass
class ModelConfig:
    # ---- الأساس (نفس حقول النموذج الأصلي ونفس القيم => Dense أصلي عند n_experts=0) ----
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    ffn_hidden: int = 2048          # عرض FFN في الطبقات الـ Dense
    max_seq_len: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    # ---- إضافات ----
    n_kv_heads: int = 0             # GQA: 0 => = n_heads (MHA كالأصلي)
    norm_eps: float = 1e-6
    # ---- تمديد سياق RoPE (none => RoPE القياسي كما كان؛ كلها لا تغيّر شكل الأوزان) ----
    rope_scaling: str = "none"          # none | linear | ntk | yarn | llama3
    rope_scaling_factor: float = 1.0    # نسبة التمديد = السياق الجديد / الأصلي
    rope_original_max_seq_len: int = 0  # طول التدريب الأصلي (0 => max_seq_len / factor) لـ yarn و llama3
    rope_low_freq_factor: float = 1.0   # llama3
    rope_high_freq_factor: float = 4.0  # llama3
    rope_beta_fast: float = 32.0        # yarn
    rope_beta_slow: float = 1.0         # yarn
    rope_attn_factor: float = 0.0       # yarn: 0 => 0.1*ln(factor)+1
    # ---- MoE (n_experts=0 => نموذج Dense بالكامل) ----
    n_experts: int = 0              # عدد الخبراء الموجّهين (routed)
    top_k: int = 2                  # عدد الخبراء لكل توكن
    moe_ffn_hidden: int = 0         # عرض كل خبير (0 => ffn_hidden)
    n_shared_experts: int = 0       # خبراء مشتركون يعملون على كل التوكنز
    shared_ffn_hidden: int = 0      # عرض كل خبير مشترك (0 => عرض الخبير الموجّه)
    first_dense_layers: int = 1     # أول N طبقات تبقى Dense (Hybrid)
    moe_layer_interval: int = 1     # بعدها: MoE كل n طبقة (1 = كل الطبقات)
    norm_topk_prob: bool = True     # إعادة تطبيع أوزان top-k لتجمع 1
    router_aux_loss_coef: float = 0.01    # Load-balancing loss
    router_z_loss_coef: float = 0.001     # Router z-loss
    router_bias_update_rate: float = 0.0  # >0 => Balance Bias (aux-loss-free) بعد كل خطوة
    router_jitter: float = 0.0            # ضوضاء ضربية على لوجيتس الراوتر أثناء التدريب
    name: str = ""

    # ---------------- خصائص مشتقة ----------------
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @property
    def expert_hidden(self) -> int:
        return self.moe_ffn_hidden or self.ffn_hidden

    @property
    def shared_hidden(self) -> int:
        """العرض الكلي المدمج لكل الخبراء المشتركين (مجموع n خبير = SwiGLU واحد بعرض n*h)."""
        return (self.shared_ffn_hidden or self.expert_hidden) * self.n_shared_experts

    def rope_params(self):
        """(inv_freq: list[float], attention_factor) — تُستخدم لبناء جداول cos/sin."""
        inv = compute_rope_inv_freq(
            self.head_dim, self.rope_theta, self.rope_scaling, self.rope_scaling_factor,
            self.max_seq_len, self.rope_original_max_seq_len, self.rope_low_freq_factor,
            self.rope_high_freq_factor, self.rope_beta_fast, self.rope_beta_slow)
        return inv, rope_attention_factor(self.rope_scaling, self.rope_scaling_factor, self.rope_attn_factor)

    def is_moe_layer(self, i: int) -> bool:
        if self.n_experts <= 0 or i < self.first_dense_layers:
            return False
        return (i - self.first_dense_layers) % max(1, self.moe_layer_interval) == 0

    @property
    def moe_layer_ids(self):
        return [i for i in range(self.n_layers) if self.is_moe_layer(i)]

    # ---------------- أدوات ----------------
    def validate(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.kv_heads == 0, "n_heads must be divisible by n_kv_heads (GQA)"
        assert self.head_dim % 2 == 0, "head_dim must be even (RoPE)"
        assert self.n_kv_heads >= 0, "n_kv_heads must be >= 0 (0 => n_heads)"
        assert self.rope_theta > 0, "rope_theta must be > 0"
        assert self.rope_scaling in ROPE_SCALING_TYPES, f"rope_scaling must be one of {ROPE_SCALING_TYPES}"
        if self.rope_scaling != "none":
            assert self.rope_scaling_factor >= 1.0, "rope_scaling_factor must be >= 1"
            assert self.rope_original_max_seq_len >= 0, "rope_original_max_seq_len must be >= 0"
            if self.rope_original_max_seq_len:
                assert self.rope_original_max_seq_len <= self.max_seq_len, \
                    "rope_original_max_seq_len must be <= max_seq_len"
        if self.rope_scaling == "ntk":
            assert self.head_dim > 2, "ntk scaling needs head_dim > 2"
        if self.rope_scaling == "llama3":
            assert 0 < self.rope_low_freq_factor < self.rope_high_freq_factor, \
                "llama3 scaling needs 0 < low_freq_factor < high_freq_factor"
        if self.rope_scaling == "yarn":
            assert 0 < self.rope_beta_slow < self.rope_beta_fast, "yarn needs 0 < beta_slow < beta_fast"
        if self.n_experts > 0:
            assert 1 <= self.top_k <= self.n_experts, "need 1 <= top_k <= n_experts"
            assert self.first_dense_layers < self.n_layers, "no MoE layers left: lower first_dense_layers"
        return self

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d, strict=False):
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if strict and unknown:
            raise ValueError(f"unknown model config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in d.items() if k in names})

    def replace(self, **kw):
        d = self.to_dict()
        d.update({k: v for k, v in kw.items() if v is not None})
        return ModelConfig.from_dict(d)


def resolve_model_config_path(spec) -> Path:
    p = Path(spec)
    if p.suffix in (".yaml", ".yml"):
        if p.exists():
            return p
        alt = MODEL_CONFIG_DIR / p.name
        if alt.exists():
            return alt
        raise FileNotFoundError(spec)
    for ext in (".yaml", ".yml"):
        alt = MODEL_CONFIG_DIR / f"{spec}{ext}"
        if alt.exists():
            return alt
    raise FileNotFoundError(f"model preset '{spec}' not found in {MODEL_CONFIG_DIR}")


def load_model_config(spec, **overrides) -> ModelConfig:
    """spec: اسم preset (مثل tiny_moe) أو مسار ملف YAML. القيم None في overrides تُتجاهل."""
    import yaml
    path = resolve_model_config_path(spec)
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data = data.get("model", data)
    data.setdefault("name", path.stem)
    cfg = ModelConfig.from_dict(data, strict=True)
    cfg = cfg.replace(**overrides)
    return cfg.validate()


def list_presets():
    return sorted(p.stem for p in MODEL_CONFIG_DIR.glob("*.y*ml"))
