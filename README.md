# LOME — Hybrid Dense + MoE Language Model (Trained from Scratch)

Decoder-only Causal Transformer with **RoPE + RMSNorm + SwiGLU + GQA + KV-cache**, and **MoE** layers (Top-K Routing,
Load-Balancing Loss, Router Z-Loss, Shared Experts, Balance Bias). There are no pretrained weights; all weights are trained from scratch.
The original files (`model.py`, `train.py`, `chat_model.py`, `data_prep.py`, `template.py`) are still present with the same names and interfaces.

## Installation
```bash
pip install -r requirements.txt        # torch>=2.1, tokenizers, numpy, pyyaml
```

## Comprehensive Quick Test (CPU, minutes)
```bash
bash scripts/quickstart.sh             # tokenizer -> pretrain -> SFT -> chat
```

## The Actual Steps
```bash
# 1) Tokenizer + corpus encoding (each line = a document/paragraph)
python data_prep.py tokenizer --files corpus.txt --out tokenizer.json --vocab_size 32000
python data_prep.py encode --tokenizer tokenizer.json --files corpus.txt --out train.bin
python data_prep.py chat-check --tokenizer tokenizer.json --files chat.jsonl --max_len 1024   # check SFT data

# 2) Pretrain from scratch
python train.py --mode pretrain --model small_moe --data train.bin --tokenizer tokenizer.json --out runs/pre \
    --batch_size 8 --accum 16 --lr 6e-4 --grad_checkpointing
#    or:  python train.py --config configs/train/pretrain_small.yaml --data train.bin

# 3) SFT (Chat Template + Assistant Loss Masking: loss on the assistant reply and <|eos|> only)
python train.py --mode sft --data chat.jsonl --tokenizer tokenizer.json --init_from runs/pre/best.pt --out runs/sft --lr 1e-4

# 4) Resume an interrupted training run
python train.py <same commands> --resume auto

# 5) Chat
python chat_model.py --ckpt runs/sft/best.pt --tokenizer tokenizer.json --vision "image description" --show_routing
```
`chat.jsonl` format: `{"system": "...", "turns": [{"vision": "...", "user": "...", "assistant": "..."}]}` (`system`/`vision` are optional).

## Sizes (configs/model/*.yaml)
| Preset | Use | Total | Active |
|---|---|---|---|
| `dense_base` | The original Dense model (baseline) | 49.9M | 49.9M |
| `nano_moe` | CPU experiments | 14.7M | 8.8M |
| `tiny_moe` | Small GPU | 54.4M | 29.6M |
| `small_moe` | GPU 16–24GB | 249.7M | 68.0M |
| `base_moe` | GPU 40–80GB | 625.8M | 163.4M |
| `medium_moe` | Small cluster | 1.89B | 433M |
| `large_moe` | Future expansion | 13.0B | 2.08B |

(Numbers are with a 32000 vocabulary for the large sizes, and 16000 for nano.) Create your own size by copying any YAML and editing it, then `--model path/to/file.yaml`.
Calculating parameters, memory, and cost:
```bash
python tools/model_stats.py --all
python tools/model_stats.py --model small_moe --batch 8 --seq 2048 --grad_ckpt --tokens 2e9 --gpu_tflops 312 --mfu 0.35
python tools/model_stats.py --model tiny_moe --verify      # matches the formula against the actual model (requires torch)
```
Key MoE fields: `n_experts, top_k, moe_ffn_hidden, n_shared_experts, first_dense_layers` (Dense layers first = Hybrid),
`moe_layer_interval`, `router_aux_loss_coef`, `router_z_loss_coef`, `router_bias_update_rate` (>0 enables Balance Bias).
`n_experts: 0` gives a fully Dense model; and `n_kv_heads: n_heads` gives MHA, in which case the original model's checkpoints are compatible.

## MoE Monitoring
During training the following are printed/logged: `maxvio`, `entropy`, `top_share`, `min_ratio`, the number of dead/under-used experts, and warnings of
routing collapse (`[moe-warn]`). The files in the run folder: `metrics.jsonl` (loss/lr/grad_norm/tok/s),
`moe_stats.jsonl` (load distribution of each expert per layer), `run_config.json`.
If collapse appears: raise `router_aux_loss_coef`, or enable `router_bias_update_rate: 0.001`, or lower `lr`.

## Context Extension (RoPE)
`rope_scaling`: `none` (default) | `linear` | `ntk` | `yarn` | `llama3` with `rope_scaling_factor` and `rope_original_max_seq_len`
(see `cybersec_lm/rope_freqs.py` and `CHANGES.md`). They do not change the shape of the weights, so they can be enabled with `--init_from` while raising `--max_seq_len`.

## Project Structure
```
cybersec_lm/  config.py params.py layers.py moe.py model.py monitor.py data.py trainer.py
              generation.py checkpoint.py template.py integration.py rope_freqs.py
configs/model/*.yaml   configs/train/*.yaml    tools/    scripts/    tests/
train.py chat_model.py data_prep.py model.py template.py   (the original entry points)
```
Checkpoints: `best.pt` (weights only for inference), `final.pt`, and `last.pt` (full state for resuming), and `step_*.pt` (with `--keep_last`).

## Notes
- Automatic Mixed Precision: bf16 if available, otherwise fp16 + GradScaler; fp32 on CPU. Use `--precision` to control it.
- `--grad_checkpointing` reduces memory. `--compile` works best with Dense models (dynamic expert dispatch causes graph breaks).
- The current MoE implementation is single-device (Dropless, no Expert Parallelism). The large sizes require adding parallelism later.
- Integration with vision: text via `<|vision_context|>` as before, or embeddings via `GPT.forward(inputs_embeds=...)`
  and the `cybersec_lm/integration.py` interface — without changing the language model.
- Tests: `pip install -r requirements-dev.txt && pytest tests` (includes reference tests in `tests/test_reference.py`).
- Engineering changes and what has not been verified: **`CHANGES.md`**.
- Project issues and what has not been resolved can be found in **`the Issues section`**.
- The model training files are **`for testing purposes only`**. These sample data sets are not related to the project's main goal, but are used solely for verifying performance.
- This project is still under development. I welcome your contributions and suggestions to help resolve any issues.🤗

=======
# Lome
Lome is a local AI model designed to run efficiently on your personal device's GPU
