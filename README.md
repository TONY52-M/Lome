# cybersec_ai_project — نموذج لغة Hybrid Dense + MoE (تدريب من الصفر)

Decoder-only Causal Transformer مع **RoPE + RMSNorm + SwiGLU + GQA + KV-cache**، وطبقات **MoE** (Top-K Routing،
Load-Balancing Loss، Router Z-Loss، Shared Experts، Balance Bias). لا توجد أي أوزان مسبقة؛ كل الأوزان تُدرَّب من الصفر.
الملفات الأصلية (`model.py`, `train.py`, `chat_model.py`, `data_prep.py`, `template.py`) ما زالت موجودة بنفس الأسماء والواجهات.

## التثبيت
```bash
pip install -r requirements.txt        # torch>=2.1, tokenizers, numpy, pyyaml
```

## تجربة سريعة شاملة (CPU، دقائق)
```bash
bash scripts/quickstart.sh             # tokenizer -> pretrain -> SFT -> محادثة
```

## الخطوات الفعلية
```bash
# 1) Tokenizer + ترميز الكوربس (كل سطر = مستند/فقرة)
python data_prep.py tokenizer --files corpus.txt --out tokenizer.json --vocab_size 32000
python data_prep.py encode --tokenizer tokenizer.json --files corpus.txt --out train.bin
python data_prep.py chat-check --tokenizer tokenizer.json --files chat.jsonl --max_len 1024   # فحص بيانات SFT

# 2) Pretrain من الصفر
python train.py --mode pretrain --model small_moe --data train.bin --tokenizer tokenizer.json --out runs/pre \
    --batch_size 8 --accum 16 --lr 6e-4 --grad_checkpointing
#    أو:  python train.py --config configs/train/pretrain_small.yaml --data train.bin

# 3) SFT (Chat Template + Assistant Loss Masking: الخسارة على رد المساعد و <|eos|> فقط)
python train.py --mode sft --data chat.jsonl --tokenizer tokenizer.json --init_from runs/pre/best.pt --out runs/sft --lr 1e-4

# 4) استكمال تدريب متوقف
python train.py <نفس الأوامر> --resume auto

# 5) محادثة
python chat_model.py --ckpt runs/sft/best.pt --tokenizer tokenizer.json --vision "وصف الصورة" --show_routing
```
صيغة `chat.jsonl`: `{"system": "...", "turns": [{"vision": "...", "user": "...", "assistant": "..."}]}` (`system`/`vision` اختياريان).

## الأحجام (configs/model/*.yaml)
| Preset | الاستخدام | إجمالي | نشط |
|---|---|---|---|
| `dense_base` | النموذج الأصلي Dense (خط أساس) | 49.9M | 49.9M |
| `nano_moe` | تجارب على CPU | 14.7M | 8.8M |
| `tiny_moe` | GPU صغير | 54.4M | 29.6M |
| `small_moe` | GPU 16–24GB | 249.7M | 68.0M |
| `base_moe` | GPU 40–80GB | 625.8M | 163.4M |
| `medium_moe` | عنقود صغير | 1.89B | 433M |
| `large_moe` | توسع مستقبلي | 13.0B | 2.08B |

(الأرقام بقاموس 32000 للأحجام الكبيرة، و16000 لـ nano.) أنشئ حجمك بنسخ أي YAML وتعديله، ثم `--model path/to/file.yaml`.
حساب المعاملات والذاكرة والتكلفة:
```bash
python tools/model_stats.py --all
python tools/model_stats.py --model small_moe --batch 8 --seq 2048 --grad_ckpt --tokens 2e9 --gpu_tflops 312 --mfu 0.35
python tools/model_stats.py --model tiny_moe --verify      # يطابق الصيغة مع النموذج الفعلي (يتطلب torch)
```
أهم حقول MoE: `n_experts, top_k, moe_ffn_hidden, n_shared_experts, first_dense_layers` (طبقات Dense أولًا = Hybrid)،
`moe_layer_interval`، `router_aux_loss_coef`, `router_z_loss_coef`, `router_bias_update_rate` (>0 يفعّل Balance Bias).
`n_experts: 0` يعطي نموذجًا Dense بالكامل؛ و`n_kv_heads: n_heads` يعطي MHA وتتوافق عندها checkpoints النموذج الأصلي.

## مراقبة MoE
أثناء التدريب تُطبع/تُسجَّل: `maxvio`, `entropy`, `top_share`, `min_ratio`, عدد الخبراء الميتة/قليلة الاستخدام، وتحذيرات
انهيار التوجيه (`[moe-warn]`). الملفات في مجلد التشغيل: `metrics.jsonl` (loss/lr/grad_norm/tok/s)،
`moe_stats.jsonl` (توزيع حمل كل خبير لكل طبقة)، `run_config.json`.
إن ظهر انهيار: ارفع `router_aux_loss_coef`، أو فعّل `router_bias_update_rate: 0.001`، أو خفّض `lr`.

## تمديد السياق (RoPE)
`rope_scaling`: `none` (افتراضي) | `linear` | `ntk` | `yarn` | `llama3` مع `rope_scaling_factor` و`rope_original_max_seq_len`
(انظر `cybersec_lm/rope_freqs.py` و`CHANGES.md`). لا تغيّر شكل الأوزان، فيمكن تفعيلها عند `--init_from` مع رفع `--max_seq_len`.

## هيكل المشروع
```
cybersec_lm/  config.py params.py layers.py moe.py model.py monitor.py data.py trainer.py
              generation.py checkpoint.py template.py integration.py rope_freqs.py
configs/model/*.yaml   configs/train/*.yaml    tools/    scripts/    tests/
train.py chat_model.py data_prep.py model.py template.py   (نقاط الدخول الأصلية)
```
Checkpoints: `best.pt` (أوزان فقط للاستدلال) و`final.pt` و`last.pt` (حالة كاملة للاستكمال) و`step_*.pt` (مع `--keep_last`).

## ملاحظات
- Mixed Precision تلقائي: bf16 إن توفر وإلا fp16 + GradScaler؛ على CPU fp32. `--precision` للتحكم.
- `--grad_checkpointing` يقلل الذاكرة. `--compile` أفضل مع النماذج Dense (توزيع الخبراء الديناميكي يسبب graph breaks).
- التنفيذ الحالي لـ MoE على جهاز واحد (Dropless، بدون Expert Parallelism). الأحجام الكبيرة تتطلب إضافة توازي لاحقًا.
- الدمج مع الرؤية: النص عبر `<|vision_context|>` كما كان، أو embeddings عبر `GPT.forward(inputs_embeds=...)`
  وواجهة `cybersec_lm/integration.py` — دون تغيير نموذج اللغة.
- الاختبارات: `pip install -r requirements-dev.txt && pytest tests` (تتضمن اختبارات مرجعية في `tests/test_reference.py`).
- التغييرات الهندسية وما لم يُتحقق منه: **`CHANGES.md`**.
