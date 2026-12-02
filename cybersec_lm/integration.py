"""نقاط دمج مستقبلية مع مشروع الرؤية/توليد الصور دون المساس بنموذج اللغة.

المسار 1 (قائم): نص — موديل الرؤية يُنتج وصفًا نصيًا يُمرَّر كـ vision_output_text (<|vision_context|>).
المسار 2 (جاهز للتوسع): embeddings — محوّل رؤية يُنتج (n, d_model) تُحقن عبر GPT.forward(inputs_embeds=...).
"""
from abc import ABC, abstractmethod

import torch


class VisionAdapter(ABC):
    """واجهة يطبّقها مشروع الرؤية. لا يعتمد نموذج اللغة على أي مكتبة رؤية."""

    @abstractmethod
    def describe(self, image) -> str:
        """يرجع وصفًا نصيًا للصورة (المسار 1)."""

    def embed(self, image, d_model: int) -> torch.Tensor:
        """اختياري (المسار 2): يرجع (n_tokens, d_model)."""
        raise NotImplementedError


@torch.no_grad()
def splice_embeddings(model, ids, vision_embeds, insert_at):
    """يبني inputs_embeds بإدراج vision_embeds (n,d) داخل embeddings النص عند الموضع insert_at.
    ids: قائمة توكنز. يرجع tensor (1, len(ids)+n, d). استخدمه مع model(inputs_embeds=...)."""
    dev = next(model.parameters()).device
    txt = model.embed_tokens(torch.tensor([ids], device=dev))
    v = vision_embeds.to(dev, txt.dtype)[None]
    return torch.cat([txt[:, :insert_at], v, txt[:, insert_at:]], dim=1)
