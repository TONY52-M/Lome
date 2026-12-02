"""مراقبة توزيع الخبراء: مقاييس توازن الحمل، الخبراء غير المستخدمين، انهيار التوجيه."""
import math

import torch


class MoEMonitor:
    """يجمع counts/probs لكل طبقة MoE عبر نافذة من الخطوات ثم يحسب المقاييس عند summary().

    المقاييس لكل طبقة:
      max_vio      = (max_load - mean_load) / mean_load     (0 = متوازن تمامًا)
      cv           = std/mean للحمل
      entropy_norm = إنتروبيا توزيع الحمل / log(E)           (1 = منتظم، 0 = انهيار على خبير واحد)
      top_share    = حصة أكثر خبير ازدحامًا من التعيينات
      min_ratio    = أقل حمل / الحمل العادل
      n_dead       = خبراء بلا أي توكن في النافذة ؛ n_underused = حملهم < underused_frac × العادل
      router_entropy_norm = إنتروبيا متوسط احتمالات الراوتر (ثقة/تشتت الراوتر)
    """

    def __init__(self, layer_ids, n_experts, top_k=2, underused_frac=0.1, collapse_entropy=0.6,
                 patience=3):
        self.layer_ids, self.E, self.k = list(layer_ids), n_experts, top_k
        self.underused_frac, self.collapse_entropy, self.patience = underused_frac, collapse_entropy, patience
        self.dead_streak = {li: torch.zeros(n_experts, dtype=torch.long) for li in self.layer_ids}
        self.reset()

    def reset(self):
        self.counts = [torch.zeros(self.E, dtype=torch.float64) for _ in self.layer_ids]
        self.probs = [torch.zeros(self.E, dtype=torch.float64) for _ in self.layer_ids]
        self.n_updates = 0

    @torch.no_grad()
    def update(self, counts, probs=None):
        for i, c in enumerate(counts):
            self.counts[i] += c.detach().double().cpu()
            if probs is not None:
                self.probs[i] += probs[i].detach().double().cpu()
        self.n_updates += 1

    @staticmethod
    def _entropy_norm(p, E):
        p = p[p > 0]
        if E <= 1 or len(p) == 0:
            return 1.0
        return float(-(p * p.log()).sum() / math.log(E))

    def summary(self, reset=True):
        layers, warnings = {}, []
        for i, li in enumerate(self.layer_ids):
            c = self.counts[i]
            tot = float(c.sum())
            if tot <= 0:
                continue
            f = c / tot
            mean = float(c.mean())
            fair = 1.0 / self.E
            dead = (c == 0)
            self.dead_streak[li] = torch.where(dead, self.dead_streak[li] + 1,
                                               torch.zeros_like(self.dead_streak[li]))
            ent = self._entropy_norm(f, self.E)
            stats = {
                "max_vio": (float(c.max()) - mean) / mean,
                "cv": float(c.std(unbiased=False)) / mean,
                "entropy_norm": ent,
                "top_share": float(f.max()),
                "min_ratio": float(f.min()) / fair,
                "n_dead": int(dead.sum()),
                "n_underused": int((f < self.underused_frac * fair).sum()),
                "load": [round(float(v), 5) for v in f],
            }
            if self.n_updates and float(self.probs[i].sum()) > 0:
                pm = self.probs[i] / self.probs[i].sum()
                stats["router_entropy_norm"] = self._entropy_norm(pm, self.E)
            persistent = [e for e in range(self.E) if int(self.dead_streak[li][e]) >= self.patience]
            stats["persistently_dead"] = persistent
            thr = max(0.5, 5 * fair)
            collapsed = ent < self.collapse_entropy or stats["top_share"] > thr
            stats["collapse"] = bool(collapsed)
            layers[li] = stats
            if collapsed:
                warnings.append(f"layer {li}: routing collapse (entropy={ent:.2f}, top_share={stats['top_share']:.2f})")
            if persistent:
                warnings.append(f"layer {li}: dead experts for {self.patience}+ windows: {persistent}")
            elif stats["n_underused"]:
                warnings.append(f"layer {li}: {stats['n_underused']} underused expert(s)")
        agg = {}
        if layers:
            for key in ("max_vio", "cv", "entropy_norm", "top_share", "min_ratio"):
                agg[key] = sum(s[key] for s in layers.values()) / len(layers)
            agg["n_dead"] = sum(s["n_dead"] for s in layers.values())
            agg["n_underused"] = sum(s["n_underused"] for s in layers.values())
            agg["n_collapsed_layers"] = sum(s["collapse"] for s in layers.values())
        out = {"agg": agg, "layers": layers, "warnings": warnings}
        if reset:
            self.reset()
        return out

    @staticmethod
    def format_line(s):
        a = s["agg"]
        if not a:
            return "moe: (no data)"
        return (f"moe: maxvio {a['max_vio']:.2f} ent {a['entropy_norm']:.3f} top_share {a['top_share']:.2f} "
                f"min_ratio {a['min_ratio']:.2f} dead {a['n_dead']} underused {a['n_underused']} "
                f"collapsed_layers {a['n_collapsed_layers']}")
