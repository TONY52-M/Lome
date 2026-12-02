"""Mixture-of-Experts: Top-K Router + Load-Balancing Loss + Router Z-Loss + Shared Experts + Balance Bias."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import SwiGLU


class Router(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.E, self.k = cfg.n_experts, cfg.top_k
        self.norm_topk = cfg.norm_topk_prob
        self.jitter = cfg.router_jitter
        self.gate = nn.Linear(cfg.d_model, self.E, bias=False)
        # Balance Bias: يؤثر على *اختيار* الخبراء فقط وليس على أوزان المزج (aux-loss-free balancing)
        self.register_buffer("balance_bias", torch.zeros(self.E))

    def forward(self, x, m=None):
        """x: (N, D) ; m: (N,) float mask (1=توكن حقيقي، 0=padding) أو None.
        يرجع: topk_idx (N,k), topk_w (N,k), lb_loss, z_loss, counts (E,), mean_probs (E,)"""
        with torch.autocast(device_type=x.device.type, enabled=False):   # الراوتر دائمًا fp32
            logits = F.linear(x.float(), self.gate.weight.float())       # (N, E)
            if self.training and self.jitter > 0:
                logits = logits * (1.0 + (torch.rand_like(logits) * 2 - 1) * self.jitter)
            probs = logits.softmax(dim=-1)
            topk_idx = (probs + self.balance_bias.float()).topk(self.k, dim=-1).indices
            topk_w = probs.gather(-1, topk_idx)
            if self.norm_topk:
                topk_w = topk_w / topk_w.sum(-1, keepdim=True).clamp_min(1e-9)

            N = x.shape[0]
            if m is None:
                w_flat = torch.ones(N * self.k, device=x.device)
                n_valid = torch.tensor(float(N), device=x.device)
                P = probs.mean(0)
                z = torch.logsumexp(logits, dim=-1).pow(2).mean()
            else:
                w_flat = m[:, None].expand(-1, self.k).reshape(-1)
                n_valid = m.sum().clamp_min(1.0)
                P = (probs * m[:, None]).sum(0) / n_valid
                z = (torch.logsumexp(logits, dim=-1).pow(2) * m).sum() / n_valid
            counts = torch.zeros(self.E, device=x.device).index_add_(0, topk_idx.reshape(-1), w_flat)
            f = counts / (n_valid * self.k)                      # حصة كل خبير من التعيينات
            lb = self.E * (f.detach() * P).sum()                 # Switch/GShard: =1 عند التوزيع المنتظم
        return topk_idx, topk_w, lb, z, counts.detach(), P.detach()

    @torch.no_grad()
    def update_balance_bias(self, counts, rate):
        """bias_e += rate * sign(mean_load - load_e): الخبير قليل الحمل يُفضَّل في الاختيار التالي."""
        if counts.sum() <= 0:
            return
        counts = counts.to(self.balance_bias.device).float()
        self.balance_bias.add_(rate * torch.sign(counts.mean() - counts))


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.E, self.k = cfg.n_experts, cfg.top_k
        self.router = Router(cfg)
        self.experts = nn.ModuleList(SwiGLU(cfg.d_model, cfg.expert_hidden) for _ in range(self.E))
        # n خبير مشترك بعرض h كل منهم  ==  SwiGLU واحد بعرض n*h (نفس الدالة بالضبط، أسرع)
        self.shared = SwiGLU(cfg.d_model, cfg.shared_hidden) if cfg.n_shared_experts > 0 else None

    def forward(self, x, token_mask=None):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        m = token_mask.reshape(-1).float() if token_mask is not None else None
        idx, w, lb, z, counts, probs = self.router(xf, m)

        # --- Dropless dispatch: gather واحد -> كل خبير على مقطع متجاور -> إعادة ترتيب حتمية -> مزج بالأوزان ---
        # (بدل index_add_ لكل خبير: أقل kernels، لا عمليات ذرّية في forward، ونتيجة حتمية بترتيب k ثابت)
        flat = idx.reshape(-1)                                   # (N*k,) ; الموضع n*k+j => التوكن n
        order = torch.sort(flat, stable=True)[1]                 # ترتيب مستقر => حتمي
        tok = torch.div(order, self.k, rounding_mode="floor")    # التوكن الأصلي لكل موضع مرتب
        sizes = torch.bincount(flat, minlength=self.E).tolist()  # مزامنة واحدة لكل طبقة (الأشكال ديناميكية)
        xs = xf.index_select(0, tok)                             # (N*k, D) مجمّعة حسب الخبير
        ys = [self.experts[e](xe) for e, xe in enumerate(xs.split(sizes)) if xe.shape[0] > 0]
        y = torch.cat(ys, dim=0)                                 # (N*k, D) بنفس ترتيب xs
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
        y = y.index_select(0, inv).view(-1, self.k, D)           # (N, k, D) بترتيب top-k الأصلي
        out = (y.float() * w.unsqueeze(-1)).sum(dim=1).to(xf.dtype)
        if self.shared is not None:
            out = out + self.shared(xf).to(out.dtype)
        return out.view(B, T, D), (lb, z, counts, probs)
