"""التوليد: Sampling (temperature/top-k/top-p/min-p/repetition penalty) + KV-cache + بث التوكنز."""
from dataclasses import dataclass

import torch


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7        # <=0 => greedy
    top_k: int = 50
    top_p: float = 0.9
    min_p: float = 0.0
    repetition_penalty: float = 1.1
    seed: int = None


def sample_next(logits, generated, temperature, top_k, top_p, rep_pen, blocked, min_p=0.0):
    logits = logits.float().clone()
    if blocked:
        logits[list(blocked)] = float("-inf")
    if rep_pen != 1.0 and generated:
        idx = torch.tensor(sorted(set(generated)), device=logits.device)
        l = logits[idx]
        logits[idx] = torch.where(l < 0, l * rep_pen, l / rep_pen)
    if temperature <= 0:
        return int(logits.argmax().item())
    logits = logits / max(temperature, 1e-5)
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p < 1.0:
        sl, si = torch.sort(logits, descending=True)
        probs = torch.softmax(sl, dim=-1)
        remove = (probs.cumsum(-1) - probs) > top_p
        sl[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, si, sl)
    if min_p > 0:
        probs = torch.softmax(logits, dim=-1)
        logits[probs < min_p * probs.max()] = float("-inf")
    return torch.multinomial(torch.softmax(logits, dim=-1), 1).item()


@torch.no_grad()
def generate_tokens(model, prompt_ids, gen: GenerationConfig, eos_id, blocked_ids=(), device=None,
                    aux_cb=None):
    """مولّد (generator) يُخرج التوكنز واحدًا واحدًا باستخدام KV-cache.
    aux_cb(aux_dict): استدعاء اختياري بعد كل forward لجمع إحصائيات توجيه الخبراء."""
    model.eval()
    dev = device or next(model.parameters()).device
    max_len = model.cfg.max_seq_len
    ids = list(prompt_ids)
    if len(ids) >= max_len:
        ids = [ids[0]] + ids[-(max_len - 2):]
    if gen.seed is not None:
        torch.manual_seed(gen.seed)
    want_aux = aux_cb is not None

    def fwd(x, **kw):
        out = model(x, use_cache=True, return_aux=want_aux, **kw)
        if want_aux:
            aux_cb(out[2])
        return out[0], out[1]

    logits, past = fwd(torch.tensor([ids], device=dev), last_only=True)
    pos, out = len(ids), []
    for _ in range(gen.max_new_tokens):
        nxt = sample_next(logits[0, -1], out, gen.temperature, gen.top_k, gen.top_p,
                          gen.repetition_penalty, blocked_ids, gen.min_p)
        if nxt == eos_id:
            break
        out.append(nxt)
        yield nxt
        if pos >= max_len:
            break
        logits, past = fwd(torch.tensor([[nxt]], device=dev), past=past, start_pos=pos)
        pos += 1
