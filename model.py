"""توافق مع الاسم الأصلي: الكود الفعلي في cybersec_lm/ (model.py, layers.py, moe.py)"""
from cybersec_lm.model import GPT, ModelConfig, Block  # noqa: F401
from cybersec_lm.layers import RMSNorm, SwiGLU, Attention, rope_tables, apply_rope  # noqa: F401
