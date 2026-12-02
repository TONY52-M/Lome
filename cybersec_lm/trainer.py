"""Training pipeline (Pretrain / SFT) — من الصفر، بدون أوزان مسبقة.

Pretrain: python train.py --mode pretrain --data train.bin --tokenizer tokenizer.json --out runs/pre --model tiny_moe
SFT:      python train.py --mode sft --data chat.jsonl --tokenizer tokenizer.json --init_from runs/pre/best.pt --out runs/sft --lr 1e-4
Resume:   أضف --resume auto  (أو مسار last.pt)
chat.jsonl سطر لكل مثال: {"system": "...", "turns": [{"vision": "...", "user": "...", "assistant": "..."}]}
"""
import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoint import (load_checkpoint, prune_step_checkpoints, restore_rng, save_full,
                         save_model_only)
from .config import ModelConfig, load_model_config
from .data import PretrainData, SFTData
from .model import GPT
from .monitor import MoEMonitor
from .params import count_params, gib, human, memory_estimate
from .template import ChatTemplate

ARCH_KEYS = ["d_model", "n_layers", "n_heads", "n_kv_heads", "ffn_hidden", "max_seq_len", "dropout",
             "n_experts", "top_k", "moe_ffn_hidden", "n_shared_experts", "first_dense_layers",
             "moe_layer_interval", "router_aux_loss_coef", "router_z_loss_coef",
             "router_bias_update_rate", "router_jitter",
             "rope_theta", "rope_scaling", "rope_scaling_factor", "rope_original_max_seq_len",
             "rope_low_freq_factor", "rope_high_freq_factor", "rope_beta_fast", "rope_beta_slow",
             "rope_attn_factor"]
# يُسمح بتغييرها عند init_from/resume (لا تغيّر شكل الأوزان) — تشمل تمديد سياق RoPE
RUNTIME_KEYS = {"dropout", "max_seq_len", "router_aux_loss_coef", "router_z_loss_coef",
                "router_bias_update_rate", "router_jitter",
                "rope_theta", "rope_scaling", "rope_scaling_factor", "rope_original_max_seq_len",
                "rope_low_freq_factor", "rope_high_freq_factor", "rope_beta_fast", "rope_beta_slow",
                "rope_attn_factor"}
_STR_KEYS = {"rope_scaling"}
_FLOAT_KEYS = {"dropout", "router_aux_loss_coef", "router_z_loss_coef", "router_bias_update_rate",
               "router_jitter", "rope_theta", "rope_scaling_factor", "rope_low_freq_factor",
               "rope_high_freq_factor", "rope_beta_fast", "rope_beta_slow", "rope_attn_factor"}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="ملف YAML لإعدادات التدريب (واجهة الأوامر تتفوق عليه)")
    ap.add_argument("--mode", choices=["pretrain", "sft"], default="sft")
    ap.add_argument("--data", nargs="+", default=None)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--init_from", default=None, help="checkpoint من تدريبك أنت (مثلاً pretrain -> sft)")
    ap.add_argument("--resume", default=None, help="'auto' أو مسار last.pt لاستكمال التدريب")
    ap.add_argument("--model", default="tiny_moe", help="اسم preset أو مسار YAML في configs/model/")
    ap.add_argument("--vocab_size", type=int, default=None, help="الافتراضي: حجم قاموس الـ tokenizer")
    for k in ARCH_KEYS:
        ap.add_argument(f"--{k}", type=str if k in _STR_KEYS else float if k in _FLOAT_KEYS else int,
                        default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation -> effective batch = batch_size*accum")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--eval_iters", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=500, help="حفظ last.pt كل N خطوة (0=مع التقييم فقط)")
    ap.add_argument("--keep_last", type=int, default=0, help="احتفظ بآخر N نسخ step_*.pt (0=معطّل)")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--grad_checkpointing", action="store_true", help="يقلل الذاكرة مقابل ~30% وقت إضافي")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    return ap


def parse_args(argv=None):
    ap = build_parser()
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        import yaml
        with open(pre.config, encoding="utf-8") as f:
            d = yaml.safe_load(f) or {}
        valid = {a.dest for a in ap._actions}
        bad = set(d) - valid
        if bad:
            raise SystemExit(f"unknown keys in {pre.config}: {sorted(bad)}")
        if isinstance(d.get("data"), str):
            d["data"] = [d["data"]]
        ap.set_defaults(**d)
    args = ap.parse_args(argv)
    if not args.data:
        ap.error("--data is required (CLI or config)")
    return args


def loss_fn(logits, y, ls, reduction="mean"):
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1),
                           ignore_index=-100, label_smoothing=ls, reduction=reduction)


def main(argv=None):
    args = parse_args(argv)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dev_type = "cuda" if dev.startswith("cuda") else "cpu"
    prec = args.precision
    if prec == "auto":
        prec = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if dev_type == "cuda" else "fp32"
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(prec)
    ctx = torch.autocast(device_type=dev_type, dtype=amp_dtype) if amp_dtype else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16" and dev_type == "cuda"))
    if dev_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)

    tpl = ChatTemplate(args.tokenizer)

    # ---------------- resume / init ----------------
    resume_path = None
    if args.resume:
        cand = os.path.join(args.out, "last.pt") if args.resume == "auto" else args.resume
        if os.path.exists(cand):
            resume_path = cand
        elif args.resume != "auto":
            raise FileNotFoundError(cand)
    ck = load_checkpoint(resume_path or args.init_from, "cpu") if (resume_path or args.init_from) else None
    overrides = {k: getattr(args, k) for k in ARCH_KEYS if getattr(args, k) is not None}
    if ck is not None:
        cfg = ModelConfig.from_dict(ck["config"]).replace(
            **{k: v for k, v in overrides.items() if k in RUNTIME_KEYS})
        ignored = sorted(set(overrides) - RUNTIME_KEYS)
        if ignored:
            print(f"[info] architecture comes from checkpoint; ignoring CLI overrides: {ignored}")
    else:
        cfg = load_model_config(args.model, **overrides)
        cfg = cfg.replace(vocab_size=args.vocab_size or tpl.vocab_size)
    cfg.validate()
    assert cfg.vocab_size >= tpl.vocab_size, "model vocab_size smaller than tokenizer vocab"
    if args.mode == "pretrain":
        assert cfg.vocab_size <= 65535, "pretrain .bin uses uint16: vocab must be < 65536"
    T = cfg.max_seq_len

    # ---------------- data ----------------
    if args.mode == "pretrain":
        data = PretrainData(args.data, T, args.batch_size, dev, args.seed)
    else:
        data = SFTData(args.data, tpl, T, args.batch_size, dev, args.seed)
    np_rng = getattr(data, "rng", None)

    # ---------------- model ----------------
    model = GPT(cfg)
    model.set_grad_checkpointing(args.grad_checkpointing)
    model = model.to(dev)
    start_step, best = 0, 1e9
    opt_state = None
    if ck is not None:
        model.load_state_dict(ck["model"])
        if resume_path:
            start_step, best = ck["step"], ck.get("best") or 1e9
            opt_state = ck.get("opt")
            print(f"resumed from {resume_path} at step {start_step}")
        else:
            print("loaded weights from", args.init_from)
    pc = count_params(cfg)
    mem = memory_estimate(cfg, args.batch_size, T, args.grad_checkpointing)
    print(f"model={cfg.name or args.model} params: total {human(model.num_params())} | active "
          f"{human(pc['active'])} | experts={cfg.n_experts} top_k={cfg.top_k} shared={cfg.n_shared_experts} "
          f"moe_layers={pc['n_moe_layers']}/{cfg.n_layers}")
    print(f"device={dev} | amp={prec} | grad_ckpt={args.grad_checkpointing} | est. train mem ≈ "
          f"{gib(mem['train_total'])}")
    fwd = torch.compile(model) if args.compile else model

    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, args.beta2), fused=(dev_type == "cuda"))
    if opt_state is not None:
        opt.load_state_dict(opt_state)
        if ck.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(ck["scaler"])
        restore_rng(ck.get("rng"), np_rng)
    del ck

    is_moe = bool(model.moe_layer_ids)
    monitor = MoEMonitor(model.moe_layer_ids, cfg.n_experts, cfg.top_k) if is_moe else None
    lb_coef, z_coef = (cfg.router_aux_loss_coef, cfg.router_z_loss_coef) if is_moe else (0.0, 0.0)
    bias_rate = cfg.router_bias_update_rate if is_moe else 0.0

    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "model": cfg.to_dict(),
                   "params_total": model.num_params(), "params_active": pc["active"]}, f, indent=1,
                  ensure_ascii=False)
    metrics_f = open(os.path.join(args.out, "metrics.jsonl"), "a", encoding="utf-8")
    moe_f = open(os.path.join(args.out, "moe_stats.jsonl"), "a", encoding="utf-8")

    def log(rec, f=metrics_f):
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()

    def get_lr(s):
        if s < args.warmup:
            return args.lr * (s + 1) / args.warmup
        if s >= args.steps:
            return args.min_lr
        p = (s - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * p))

    @torch.no_grad()
    def evaluate():
        model.eval()
        ces, lbs = [], []
        mon = MoEMonitor(model.moe_layer_ids, cfg.n_experts, cfg.top_k) if is_moe else None
        for _ in range(args.eval_iters):
            x, y, tm = data.get_batch("val")
            with ctx:
                logits, _, aux = fwd(x, token_mask=tm, return_aux=True)
            ces.append(loss_fn(logits, y, 0.0).item())       # CE حقيقي بدون smoothing
            lbs.append(aux["lb_loss"].item())
            if mon:
                mon.update(aux["expert_counts"], aux["router_probs"])
        model.train()
        m = sum(ces) / len(ces)
        return m, math.exp(min(m, 20)), sum(lbs) / len(lbs), (mon.summary() if mon else None)

    def save_last(step):
        save_full(os.path.join(args.out, "last.pt"), model, cfg, step, opt, scaler, best, np_rng, vars(args))
        if args.keep_last > 0:
            save_model_only(os.path.join(args.out, f"step_{step:08d}.pt"), model, cfg, step)
            prune_step_checkpoints(args.out, args.keep_last)

    # ---------------- حلقة التدريب ----------------
    n_skipped = consec_skipped = 0
    t0, win_t, win_tokens = time.time(), time.time(), 0
    win = {"ce": 0.0, "lb": 0.0, "z": 0.0, "n": 0}
    model.train()
    step = start_step
    try:
        for step in range(start_step, args.steps + 1):
            lr = get_lr(step)
            for g in opt.param_groups:
                g["lr"] = lr
            resumed_here = (step == start_step and start_step > 0)
            if (step % args.eval_every == 0 or step == args.steps) and not resumed_here:
                vl, ppl, vlb, vsum = evaluate()
                extra = f" | {MoEMonitor.format_line(vsum)}" if vsum else ""
                print(f"[eval] step {step} val_loss {vl:.4f} ppl {ppl:.2f}{extra}")
                log({"type": "eval", "step": step, "val_loss": vl, "ppl": ppl, "val_lb_loss": vlb})
                if vsum:
                    log({"type": "eval_moe", "step": step, **vsum}, moe_f)
                    for w in vsum["warnings"]:
                        print("  [moe-warn]", w)
                if vl < best:
                    best = vl
                    save_model_only(os.path.join(args.out, "best.pt"), model, cfg, step, val_loss=vl)
                save_last(step)
            elif args.save_every and step % args.save_every == 0 and step > start_step:
                save_last(step)
            if step == args.steps:
                break

            opt.zero_grad(set_to_none=True)
            ce_tot = lb_tot = z_tot = 0.0
            step_counts = step_probs = None
            # نجلب كل micro-batches أولًا لنطبّع الخسارة بعدد التوكنز الهدف الكلي في الخطوة (وليس متوسط متوسطات):
            # في SFT يختلف عدد توكنز المساعد بين الدفعات، والمتوسط البسيط يعطي وزنًا زائدًا للدفعات الأقل توكنزًا.
            # في Pretrain (كل الدفعات متساوية) النتيجة مطابقة للسلوك السابق.
            micro = [data.get_batch("train") for _ in range(args.accum)]
            n_tgt = max(1, sum(int((y != -100).sum()) for _, y, _ in micro))
            for x, y, tm in micro:
                with ctx:
                    logits, _, aux = fwd(x, token_mask=tm, return_aux=True)
                ce = loss_fn(logits, y, args.label_smoothing, reduction="sum") / n_tgt
                loss = ce + (lb_coef * aux["lb_loss"] + z_coef * aux["z_loss"]) / args.accum
                scaler.scale(loss).backward()
                ce_tot += ce.item()
                lb_tot += float(aux["lb_loss"]) / args.accum
                z_tot += float(aux["z_loss"]) / args.accum
                win_tokens += int(tm.sum()) if tm is not None else x.numel()
                if is_moe:
                    if step_counts is None:
                        step_counts = [c.clone() for c in aux["expert_counts"]]
                        step_probs = [p.clone() for p in aux["router_probs"]]
                    else:
                        for i, (c, p) in enumerate(zip(aux["expert_counts"], aux["router_probs"])):
                            step_counts[i] += c; step_probs[i] += p
            del micro
            if not math.isfinite(ce_tot):
                save_last(step)
                raise RuntimeError(f"loss is {ce_tot} at step {step}; last.pt saved. Lower --lr or check data.")
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
            if not scaler.is_enabled() and not math.isfinite(gn):
                # bf16/fp32 لا يوجد GradScaler يتخطى الخطوة تلقائيًا: لا نطبّق تدرجات NaN/Inf على الأوزان
                n_skipped += 1; consec_skipped += 1
                print(f"[warn] step {step}: non-finite grad norm ({gn}); optimizer step skipped "
                      f"(total skipped: {n_skipped})")
                if consec_skipped >= 5:
                    save_last(step)
                    raise RuntimeError(f"{consec_skipped} consecutive non-finite grad norms at step {step}; "
                                       "last.pt saved. Lower --lr or check data.")
            else:
                consec_skipped = 0
                scaler.step(opt); scaler.update()
                if is_moe:
                    monitor.update(step_counts, [p / args.accum for p in step_probs])
                    if bias_rate > 0:
                        model.update_balance_bias(step_counts, bias_rate)
            win["ce"] += ce_tot; win["lb"] += lb_tot; win["z"] += z_tot; win["n"] += 1

            if step % args.log_every == 0:
                n = max(1, win["n"])
                dt = max(1e-9, time.time() - win_t)
                rec = {"type": "train", "step": step, "loss": win["ce"] / n, "lb_loss": win["lb"] / n,
                       "z_loss": win["z"] / n, "lr": lr, "grad_norm": gn, "tok_per_s": win_tokens / dt,
                       "skipped_steps": n_skipped,
                       "elapsed_s": time.time() - t0}
                if dev_type == "cuda":
                    rec["mem_gb"] = torch.cuda.max_memory_allocated() / 2**30
                log(rec)
                line = (f"step {step} loss {rec['loss']:.4f} lb {rec['lb_loss']:.3f} z {rec['z_loss']:.3f} "
                        f"lr {lr:.2e} gn {gn:.2f} {rec['tok_per_s']:.0f} tok/s {rec['elapsed_s']:.0f}s")
                if is_moe:
                    s = monitor.summary()
                    line += " | " + MoEMonitor.format_line(s)
                    log({"type": "train_moe", "step": step, **s}, moe_f)
                    for w in s["warnings"]:
                        line += f"\n  [moe-warn] {w}"
                print(line)
                win = {"ce": 0.0, "lb": 0.0, "z": 0.0, "n": 0}
                win_t, win_tokens = time.time(), 0
    except KeyboardInterrupt:
        print(f"\ninterrupted at step {step}: saving last.pt (resume with --resume auto)")
        save_last(step)
        return
    save_model_only(os.path.join(args.out, "final.pt"), model, cfg, args.steps)
    print("done. best val_loss:", f"{best:.4f}", "| outputs in", args.out)


if __name__ == "__main__":
    main()
