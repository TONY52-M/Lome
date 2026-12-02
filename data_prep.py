"""python data_prep.py tokenizer --files a.txt b.txt --out tokenizer.json --vocab_size 32000
   python data_prep.py encode --tokenizer tokenizer.json --files corpus.txt --out train.bin
   python data_prep.py chat-check --tokenizer tokenizer.json --files chat.jsonl --max_len 1024
(corpus.txt: كل سطر = مستند/فقرة)"""
import argparse
import json
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, normalizers
from template import SPECIAL, DEFAULT_SYSTEM, ChatTemplate


def train_tokenizer(files, out, vocab_size):
    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    tok.train(files, tr)
    tok.save(out)
    print("saved", out, "vocab:", tok.get_vocab_size())


def encode_corpus(tokenizer, files, out):
    tok = Tokenizer.from_file(tokenizer)
    assert tok.get_vocab_size() < 65536, "uint16 .bin format needs vocab < 65536"
    eos = tok.token_to_id("<|eos|>")
    chunks, buf = [], []

    def flush():
        for e in tok.encode_batch(buf):
            chunks.append(np.array(e.ids + [eos], dtype=np.uint16))
        buf.clear()

    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                buf.append(line.strip())
            if len(buf) >= 10000:
                flush()
    flush()
    arr = np.concatenate(chunks)
    arr.tofile(out)
    print("tokens:", len(arr), "->", out)


def chat_check(tokenizer, files, max_len):
    """يتحقق من ملف SFT: أسطر غير صالحة، أمثلة أطول من النافذة، نسبة توكنز المساعد."""
    tpl = ChatTemplate(tokenizer)
    n = bad = long_ = tot = train = 0
    for f in files:
        for ln, line in enumerate(open(f, encoding="utf-8"), 1):
            if not line.strip():
                continue
            n += 1
            try:
                d = json.loads(line)
                ids, m = tpl.build(d.get("system", DEFAULT_SYSTEM), d["turns"])
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"line {ln}: invalid ({type(e).__name__}: {e})")
                continue
            long_ += len(ids) > max_len
            tot += len(ids); train += sum(m)
    print(f"examples={n} invalid={bad} too_long(>{max_len})={long_} tokens={tot} "
          f"assistant_tokens={train} ({train / max(1, tot):.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokenizer", "encode", "chat-check"])
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--max_len", type=int, default=1024)
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        assert a.out, "--out required"
        train_tokenizer(a.files, a.out, a.vocab_size)
    elif a.cmd == "encode":
        assert a.out, "--out required"
        encode_corpus(a.tokenizer, a.files, a.out)
    else:
        chat_check(a.tokenizer, a.files, a.max_len)
