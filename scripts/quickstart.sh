#!/usr/bin/env bash
# اختبار شامل سريع على CPU (دقائق): tokenizer -> pretrain -> SFT -> محادثة
set -euo pipefail
cd "$(dirname "$0")/.."
python tools/make_demo_data.py
python data_prep.py tokenizer --files demo/corpus.txt --out demo/tokenizer.json --vocab_size 1500
python data_prep.py encode --tokenizer demo/tokenizer.json --files demo/corpus.txt --out demo/train.bin
python data_prep.py chat-check --tokenizer demo/tokenizer.json --files demo/chat.jsonl --max_len 256
python train.py --mode pretrain --model nano_moe --max_seq_len 128 --data demo/train.bin \
  --tokenizer demo/tokenizer.json --out runs/demo_pre --batch_size 8 --accum 1 --steps 60 \
  --lr 1e-3 --min_lr 1e-4 --warmup 5 --eval_every 20 --eval_iters 3 --log_every 10 --label_smoothing 0
python train.py --mode sft --data demo/chat.jsonl --tokenizer demo/tokenizer.json \
  --init_from runs/demo_pre/best.pt --out runs/demo_sft --batch_size 4 --accum 1 --steps 40 \
  --lr 5e-4 --min_lr 5e-5 --warmup 5 --eval_every 20 --eval_iters 3 --log_every 10
python chat_model.py --ckpt runs/demo_sft/best.pt --tokenizer demo/tokenizer.json \
  --prompt "هل ممكن أوقف هنا؟" --max_new_tokens 40 --show_routing
