"""نقطة دخول التدريب (نفس واجهة الأصل + MoE). الكود الفعلي في cybersec_lm/trainer.py
Pretrain:  python train.py --mode pretrain --data train.bin --tokenizer tokenizer.json --out runs/pre --model tiny_moe
SFT:       python train.py --mode sft --data chat.jsonl --tokenizer tokenizer.json --init_from runs/pre/best.pt --out runs/sft --lr 1e-4
Resume:    python train.py ... --resume auto
أو عبر ملف إعدادات: python train.py --config configs/train/pretrain_nano.yaml"""
from cybersec_lm.trainer import main

if __name__ == "__main__":
    main()
