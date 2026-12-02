"""حفظ/تحميل Checkpoints (ذرّي) + استكمال التدريب. صيغة الأصل محفوظة: keys = model, config, step."""
import glob
import os
import random

import numpy as np
import torch


def load_checkpoint(path, map_location="cpu"):
    # checkpoints من إنتاجنا نحن (تحتوي حالات RNG) => weights_only=False
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:   # torch قديم
        return torch.load(path, map_location=map_location)


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_model_only(path, model, cfg, step, **extra):
    """للاستدلال: أوزان + إعدادات فقط (أصغر بكثير من last.pt)."""
    _atomic_save({"model": model.state_dict(), "config": cfg.to_dict(), "step": step, **extra}, path)


def save_full(path, model, cfg, step, opt, scaler=None, best=None, np_rng=None, args=None):
    state = {
        "model": model.state_dict(), "config": cfg.to_dict(), "step": step,
        "opt": opt.state_dict(), "best": best,
        "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
        "rng": {"py": random.getstate(), "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "np": np_rng.bit_generator.state if np_rng is not None else None},
        "args": args,
    }
    _atomic_save(state, path)


def restore_rng(rng_state, np_rng=None):
    if not rng_state:
        return
    random.setstate(rng_state["py"])
    torch.set_rng_state(rng_state["torch"].cpu())
    if rng_state.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["cuda"]])
        except Exception:
            pass
    if np_rng is not None and rng_state.get("np") is not None:
        np_rng.bit_generator.state = rng_state["np"]


def prune_step_checkpoints(out_dir, keep_last):
    if keep_last <= 0:
        return
    files = sorted(glob.glob(os.path.join(out_dir, "step_*.pt")))
    for f in files[:-keep_last]:
        os.remove(f)
