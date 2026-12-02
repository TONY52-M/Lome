"""Chat template + tokenization with loss masks (train only on assistant tokens)."""
from tokenizers import Tokenizer

SPECIAL = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
           "<|system|>", "<|user|>", "<|assistant|>", "<|vision_context|>"]
DEFAULT_SYSTEM = "أنت مساعد ذكي ومحترف مخصص لتحليل المواقف المرورية والقانونية وإدارة الحوار."


def sanitize(text):
    """منع المستخدم من حقن رموز التحكم داخل النص."""
    for s in SPECIAL:
        text = text.replace(s, "")
    return text.strip()


class ChatTemplate:
    def __init__(self, tokenizer_path):
        self.tok = Tokenizer.from_file(tokenizer_path)
        self.pad, self.bos, self.eos = (self.tok.token_to_id(t) for t in ("<|pad|>", "<|bos|>", "<|eos|>"))

    def enc(self, text):
        return self.tok.encode(text).ids

    def build(self, system, turns):
        """turns: [{"user":..., "assistant":... or None, "vision":... optional}]
        returns (ids, mask) ; mask=1 للتوكنز اللي بنحسب عليها loss (رد المساعد + eos)."""
        ids, mask = [self.bos], [0]

        def add(text, train):
            t = self.enc(text)
            ids.extend(t)
            mask.extend([1 if train else 0] * len(t))

        add("<|system|>\n" + sanitize(system) + "\n", False)
        for t in turns:
            if t.get("vision"):
                add("<|vision_context|>\n" + sanitize(t["vision"]) + "\n", False)
            add("<|user|>\n" + sanitize(t["user"]) + "\n", False)
            add("<|assistant|>\n", False)
            if t.get("assistant") is not None:
                add(sanitize(t["assistant"]), True)
                ids.append(self.eos)
                mask.append(1)
        return ids, mask

    # ---------- إضافات (لا تغيّر السلوك الأصلي) ----------
    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()

    def decode(self, ids):
        return self.tok.decode(ids)
