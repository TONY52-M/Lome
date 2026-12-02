"""يولّد بيانات تجريبية صغيرة من sample_chat.jsonl لاختبار خط الأنابيب كاملًا:
   demo/corpus.txt (للـ tokenizer والـ pretrain) و demo/chat.jsonl (SFT)."""
import argparse
import json
import os
import random

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="sample_chat.jsonl")
ap.add_argument("--out", default="demo")
ap.add_argument("--repeat", type=int, default=60)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows = [json.loads(l) for l in open(a.src, encoding="utf-8") if l.strip()]
lines = []
for r in rows:
    for t in r["turns"]:
        for k in ("vision", "user", "assistant"):
            if t.get(k):
                lines.append(t[k])
random.seed(0)
with open(os.path.join(a.out, "corpus.txt"), "w", encoding="utf-8") as f:
    for _ in range(a.repeat):
        random.shuffle(lines)
        f.write("\n".join(lines) + "\n")
with open(os.path.join(a.out, "chat.jsonl"), "w", encoding="utf-8") as f:
    for _ in range(a.repeat // 3 or 1):
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("wrote", a.out)
