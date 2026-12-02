"""إحصائيات الأحجام: المعاملات الكلية/النشطة + الذاكرة + التكلفة الحسابية (بدون torch).

python tools/model_stats.py --all
python tools/model_stats.py --model small_moe --batch 8 --seq 1024 --grad_ckpt --tokens 2e9
python tools/model_stats.py --model configs/model/tiny_moe.yaml --verify   # يقارن مع النموذج الفعلي (يتطلب torch)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cybersec_lm.config import list_presets, load_model_config  # noqa: E402
from cybersec_lm.params import (count_params, cost_estimate, flops_per_token, gib, human,  # noqa: E402
                                memory_estimate)


def report(cfg, a):
    p = count_params(cfg)
    m = memory_estimate(cfg, a.batch, a.seq, a.grad_ckpt)
    c = cost_estimate(cfg, a.tokens, a.seq, a.gpu_tflops, a.mfu, a.usd_per_hour)
    fl = flops_per_token(cfg, a.seq)
    print(f"=== {cfg.name or 'config'} ===")
    print(f"  d_model={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads}/{cfg.kv_heads}kv "
          f"experts={cfg.n_experts} top_k={cfg.top_k} shared={cfg.n_shared_experts} "
          f"moe_layers={p['n_moe_layers']} dense_layers={p['n_dense_layers']} vocab={cfg.vocab_size}")
    print(f"  params total   : {human(p['total'])}  ({p['total']:,})")
    print(f"  params active  : {human(p['active'])}  ({p['active']:,})   non-embedding: "
          f"{human(p['active_non_embedding'])} / {human(p['total_non_embedding'])}")
    print(f"  per expert     : {human(p['expert'])}   shared/layer: {human(p['shared_per_layer'])}   "
          f"router/layer: {human(p['router_per_layer'])}")
    print(f"  memory (train, batch={a.batch}, seq={a.seq or cfg.max_seq_len}, ckpt={a.grad_ckpt}): "
          f"{gib(m['train_total'])}  [weights {gib(m['weights_fp32'])} + grads {gib(m['grads'])} + "
          f"adam {gib(m['optimizer'])} + act {gib(m['activations'])} + logits {gib(m['logits'])}]")
    print(f"  memory (infer) : bf16 {gib(m['inference_bf16_weights'])} | int8 {gib(m['inference_int8_weights'])} "
          f"| KV-cache/seq {gib(m['kv_cache_per_seq_bf16'])}")
    print(f"  compute        : {human(fl['train'], 'FLOPs')}/token (train) ; for {human(c['tokens'])} tokens -> "
          f"{human(c['train_flops'], 'FLOPs')} ≈ {c['gpu_hours']:.1f} GPU-h ≈ ${c['usd']:.0f}  ({c['assumptions']})")
    if a.verify:
        import torch  # noqa
        from cybersec_lm.model import GPT
        model = GPT(cfg)
        real = model.num_params()
        print(f"  VERIFY: formula={p['total']:,} actual={real:,} -> {'OK' if real == p['total'] else 'MISMATCH'}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="اسم preset أو مسار YAML")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=None)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--tokens", type=float, default=None, help="عدد توكنز التدريب (الافتراضي 20× النشطة)")
    ap.add_argument("--gpu_tflops", type=float, default=312.0)
    ap.add_argument("--mfu", type=float, default=0.35)
    ap.add_argument("--usd_per_hour", type=float, default=2.0)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.tokens:
        a.tokens = int(a.tokens)
    names = list_presets() if a.all or not a.model else [a.model]
    for n in names:
        report(load_model_config(n), a)


if __name__ == "__main__":
    main()
