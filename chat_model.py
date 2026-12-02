"""واجهة المحادثة + دمج وصف الصورة من موديل الرؤية (VLM).
python chat_model.py --ckpt runs/sft/best.pt --tokenizer tokenizer.json --vision "سيارة زرقاء بجانب علامة ممنوع الوقوف"
أوامر داخل المحادثة: /reset  /vision <نص>  /system <نص>  /stats  /set temperature=0.5 top_k=40 ...  exit"""
import argparse

import torch

from cybersec_lm.checkpoint import load_checkpoint
from cybersec_lm.generation import GenerationConfig, generate_tokens, sample_next  # noqa: F401
from cybersec_lm.model import GPT, ModelConfig
from cybersec_lm.template import ChatTemplate, DEFAULT_SYSTEM, SPECIAL

_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


class ChatModel:
    def __init__(self, ckpt, tokenizer, device=None, dtype="fp32"):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = load_checkpoint(ckpt, "cpu")
        self.cfg = ModelConfig.from_dict(ck["config"])
        self.model = GPT(self.cfg)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.dev, dtype=_DTYPES[dtype]).eval()
        # ملاحظة: GPT يعيد بناء جداول RoPE بدقة fp32 تلقائيًا عند .to(dtype) (لا حاجة لمعالجة يدوية هنا)
        self.tpl = ChatTemplate(tokenizer)
        self.eos = self.tpl.eos
        self.blocked = [self.tpl.tok.token_to_id(t) for t in SPECIAL if t != "<|eos|>"]
        self.routing = None   # إحصائيات توجيه آخر رد (قائمة counts لكل طبقة MoE)

    def _prompt_ids(self, user_input, vision_output_text, conversation_history, system_prompt, max_new_tokens):
        turns = list(conversation_history or []) + [
            {"user": user_input, "assistant": None, "vision": vision_output_text}]
        budget = self.cfg.max_seq_len - max_new_tokens
        while True:  # نشيل أقدم الأدوار لو السياق زاد عن النافذة
            ids, _ = self.tpl.build(system_prompt, turns)
            if len(ids) <= budget or len(turns) == 1:
                break
            turns = turns[1:]
        if len(ids) > budget:
            ids = [ids[0]] + ids[-(budget - 1):]
        return ids

    def stream_response(self, user_input, vision_output_text=None, conversation_history=None,
                        system_prompt=DEFAULT_SYSTEM, max_new_tokens=256, temperature=0.7, top_k=50,
                        top_p=0.9, repetition_penalty=1.1, min_p=0.0, seed=None, collect_routing=False):
        """يُخرج أجزاء النص تدريجيًا."""
        ids = self._prompt_ids(user_input, vision_output_text, conversation_history, system_prompt,
                               max_new_tokens)
        gen = GenerationConfig(max_new_tokens, temperature, top_k, top_p, min_p, repetition_penalty, seed)
        acc = []

        def cb(aux):
            for i, c in enumerate(aux["expert_counts"]):
                if len(acc) <= i:
                    acc.append(c.detach().float().cpu().clone())
                else:
                    acc[i] += c.detach().float().cpu()

        out_ids, shown = [], ""
        for t in generate_tokens(self.model, ids, gen, self.eos, self.blocked, self.dev,
                                 cb if collect_routing and self.cfg.n_experts > 0 else None):
            out_ids.append(t)
            text = self.tpl.decode(out_ids)
            if text.endswith("\ufffd"):      # بايتات UTF-8 ناقصة: ننتظر التوكن التالي
                continue
            if len(text) > len(shown):
                yield text[len(shown):]
                shown = text
        self.routing = acc or None

    @torch.no_grad()
    def generate_response(self, user_input, vision_output_text=None, conversation_history=None,
                          system_prompt=DEFAULT_SYSTEM, max_new_tokens=256, temperature=0.7,
                          top_k=50, top_p=0.9, repetition_penalty=1.1, **kw):
        """conversation_history: [{"user":..., "assistant":..., "vision": optional}, ...]"""
        parts = list(self.stream_response(user_input, vision_output_text, conversation_history,
                                          system_prompt, max_new_tokens, temperature, top_k, top_p,
                                          repetition_penalty, **kw))
        return "".join(parts).strip()

    def routing_report(self):
        if not self.routing:
            return "لا توجد إحصائيات توجيه (النموذج Dense أو لم يتم تفعيلها)."
        lines = []
        for li, c in zip(self.model.moe_layer_ids, self.routing):
            f = (c / c.sum().clamp_min(1)).tolist()
            lines.append(f"layer {li}: " + " ".join(f"{v:.2f}" for v in f))
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--vision", default=None, help="وصف الصورة من موديل الرؤية")
    ap.add_argument("--system", default=DEFAULT_SYSTEM)
    ap.add_argument("--prompt", default=None, help="رسالة واحدة ثم خروج (بدون تفاعل)")
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--min_p", type=float, default=0.0)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--dtype", choices=list(_DTYPES), default="fp32")
    ap.add_argument("--device", default=None)
    ap.add_argument("--show_routing", action="store_true", help="اطبع توزيع الخبراء بعد كل رد")
    a = ap.parse_args()

    bot = ChatModel(a.ckpt, a.tokenizer, a.device, a.dtype)
    params = dict(max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_k=a.top_k,
                  top_p=a.top_p, min_p=a.min_p, repetition_penalty=a.repetition_penalty, seed=a.seed)
    system, vision, history = a.system, a.vision, []

    def respond(q):
        print("المساعد: ", end="", flush=True)
        buf = []
        for piece in bot.stream_response(q, vision, history, system, collect_routing=a.show_routing,
                                         **params):
            print(piece, end="", flush=True)
            buf.append(piece)
        print()
        if a.show_routing:
            print(bot.routing_report())
        return "".join(buf).strip()

    if a.prompt is not None:
        respond(a.prompt)
        return
    while True:
        try:
            q = input("أنت: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in ("", "exit", "quit"):
            break
        if q == "/reset":
            history.clear(); print("(تم مسح المحادثة)"); continue
        if q.startswith("/vision"):
            vision = q[7:].strip() or None; print("(vision:", vision, ")"); continue
        if q.startswith("/system"):
            system = q[7:].strip() or DEFAULT_SYSTEM; print("(تم تغيير system)"); continue
        if q == "/stats":
            print(bot.routing_report()); continue
        if q.startswith("/set"):
            for kv in q[4:].split():
                k, _, v = kv.partition("=")
                if k in params:
                    params[k] = type(params[k])(v) if params[k] is not None else int(v)
            print(params); continue
        r = respond(q)
        history.append({"user": q, "assistant": r, "vision": vision if not history else None})


if __name__ == "__main__":
    main()
