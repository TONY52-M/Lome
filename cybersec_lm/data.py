"""تحميل البيانات: Pretrain (uint16 memmap) و SFT (jsonl + Chat Template + Assistant Loss Masking)."""
import json
import random

import numpy as np
import torch

from .template import DEFAULT_SYSTEM


class PretrainData:
    def __init__(self, files, seq_len, batch_size, device, seed=1337):
        self.T, self.bs, self.dev = seq_len, batch_size, device
        self.rng = np.random.default_rng(seed)
        self.train, self.val = [], []
        for f in files:
            d = np.memmap(f, dtype=np.uint16, mode="r")
            nval = max(seq_len + 2, len(d) // 100)
            if len(d) - nval <= seq_len + 1:
                raise ValueError(f"{f}: corpus too small ({len(d)} tokens) for seq_len={seq_len}; "
                                 f"need > {2 * seq_len + 3}. Use more data or a smaller --max_seq_len.")
            self.train.append(d[:-nval]); self.val.append(d[-nval:])
        self._pt = np.array([len(d) - seq_len - 1 for d in self.train], dtype=np.float64)
        self._pt /= self._pt.sum()
        self._pv = np.array([len(d) - seq_len - 1 for d in self.val], dtype=np.float64)
        self._pv /= self._pv.sum()
        self.n_train_tokens = sum(len(d) for d in self.train)
        print(f"pretrain tokens: train={self.n_train_tokens:,} val={sum(len(d) for d in self.val):,}")

    def get_batch(self, split):
        ds, p = (self.train, self._pt) if split == "train" else (self.val, self._pv)
        T = self.T
        which = self.rng.choice(len(ds), size=self.bs, p=p)
        xs, ys = [], []
        for w in which:
            d = ds[w]
            i = int(self.rng.integers(0, len(d) - T - 1))
            xs.append(torch.from_numpy(d[i:i + T].astype(np.int64)))
            ys.append(torch.from_numpy(d[i + 1:i + T + 1].astype(np.int64)))
        return torch.stack(xs).to(self.dev), torch.stack(ys).to(self.dev), None


class SFTData:
    def __init__(self, files, tpl, seq_len, batch_size, device, seed=1337):
        self.tpl, self.T, self.bs, self.dev = tpl, seq_len, batch_size, device
        ex, skipped_long, skipped_bad = [], 0, 0
        for f in files:
            for ln, line in enumerate(open(f, encoding="utf-8"), 1):
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    ids, m = tpl.build(d.get("system", DEFAULT_SYSTEM), d["turns"])
                except Exception as e:  # noqa: BLE001
                    skipped_bad += 1
                    print(f"[warn] {f}:{ln} skipped ({type(e).__name__}: {e})")
                    continue
                if sum(m) == 0:
                    skipped_bad += 1
                    continue
                if len(ids) > seq_len:
                    skipped_long += 1
                    continue
                ex.append((ids, m))
        if not ex:
            raise ValueError("no usable SFT examples (check data format / max_seq_len)")
        random.Random(seed).shuffle(ex)
        nv = max(1, len(ex) // 20)
        self.val = ex[:nv]
        self.train = ex[nv:] or ex
        print(f"sft examples: train={len(self.train)} val={len(self.val)} "
              f"(skipped: too_long={skipped_long} invalid={skipped_bad})")

    def get_batch(self, split):
        pool = self.train if split == "train" else self.val
        b = random.choices(pool, k=self.bs)
        L = max(len(i) for i, _ in b) - 1
        pad = self.tpl.pad
        x = torch.full((len(b), L), pad, dtype=torch.long)
        y = torch.full((len(b), L), -100, dtype=torch.long)
        tm = torch.zeros((len(b), L), dtype=torch.bool)
        for r, (ids, m) in enumerate(b):
            n = len(ids) - 1
            x[r, :n] = torch.tensor(ids[:-1])
            lab = torch.tensor([t if k else -100 for t, k in zip(ids, m)])   # Assistant Loss Masking
            y[r, :n] = lab[1:]
            tm[r, :n] = True                                                 # توكنز حقيقية (غير padding)
        return x.to(self.dev), y.to(self.dev), tm.to(self.dev)
