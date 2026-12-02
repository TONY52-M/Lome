# CHANGES — Version 0.3.0 (Engineering improvement of the architecture without adding features or rebuilding)

**Not changed:** file names, public interfaces, weight shapes/names, parameter count, checkpoint format,
the presets, the training and chat paths. `rope_scaling: none` (the default) gives the same previous RoPE.

> ⚠️ **Verification status:** the working environment in which the project was modified **has no torch and no internet**, so **no PyTorch code was run**
> (neither the model, nor the trainer, nor the `test_reference.py` tests). Details are in the last section. Run `pytest tests` on your machine first.

## Actual Changes

| # | File | Change | Reason | Changes behavior? |
|---|---|---|---|---|
| 1 | `cybersec_lm/layers.py` | GQA via `enable_gqa=True` in `scaled_dot_product_attention` (torch ≥ 2.5) instead of `repeat_interleave`; the old path remains automatically for older torch, and can be forced with `layers.NATIVE_GQA=False` | Avoid copying K/V in memory when the backend supports it | No (same mathematical function) |
| 2 | `layers.py` / `model.py` | RoPE tables are computed in float64 then converted to fp32 (they were fp32 directly) | Better precision for long positions | Difference ≲1e-5 in cos/sin |
| 3 | `model.py` | `GPT._apply` rebuilds the RoPE tables in fp32 on any `.to(dtype)`/`.bfloat16()`/`.half()` | **Actual bug:** `.to(bf16)` was rounding cos/sin to bf16 and then `chat_model.py` converted them back to fp32 after the precision was lost | Yes (fix) in bf16/fp16 inference |
| 4 | `chat_model.py` | Removed the manual re-cast line (no longer needed) | — | No |
| 5 | `rope_freqs.py` (new, pure Python) + `config.py` | Context extension options: `rope_scaling` = `none`/`linear`/`ntk`/`yarn`/`llama3` and the fields `rope_scaling_factor, rope_original_max_seq_len, rope_low/high_freq_factor, rope_beta_fast/slow, rope_attn_factor` + validation in `validate()` | Explicitly requested (context extension) | No with `none` |
| 6 | `trainer.py` | The new fields + `rope_theta` are changeable at `--init_from/--resume` (they do not change the weight shapes) → context extension via fine-tuning | Enable the options | No |
| 7 | `moe.py` | Expert dispatch: `sort(stable)` → a single `index_select` → each expert on a contiguous segment → reorder with an inverse scatter → mix with top-k weights, instead of `index_add_` per expert | No atomic operations in forward, deterministic result (fixed k order), fewer kernels | fp differences ≲1e-6 (summation order) |
| 8 | `model.py` | Structural `init_weights()` (by module type instead of matching parameter names), re-callable | Robustness (does not break if names change) | **No**: same distribution and same random number sequence (proven by logic + a bit-identical test that was not run) |
| 9 | `trainer.py` | Normalize the CE loss by the total target token count across `--accum` instead of an average of averages | In SFT the number of assistant tokens differs between batches, so batches with fewer tokens were weighted more | **Yes in SFT only** (correction); Pretrain is identical |
| 10 | `trainer.py` | When the grad-norm is non-finite (NaN/Inf) and there is no GradScaler (bf16/fp32): skip the optimizer step and log it (`skipped_steps`), and stop after 5 consecutive ones while saving `last.pt` | A NaN gradient was being applied to the weights, silently corrupting them | Yes (protection) |
| 11 | `config.py` | `validate()`: `n_kv_heads>=0`, `rope_theta>0` + RoPE checks | — | No |
| 12 | `tests/` | `test_reference.py` (26 reference torch tests) and `test_rope_freqs.py` (16 tests without torch) | As requested | — |

## What I Reviewed and Did Not Change (Intentionally)
- **Initialization distribution** N(0, 0.02) + `0.02/√(2L)` for the residual projections: correct and standard (GPT-2/Llama). I changed only the structure.
- **Router initialization** (0.02): I have no evidence, without actual training, that changing it is better; watch `maxvio/entropy` in the first hundreds of steps.
- **`label_smoothing=0.1` default in Pretrain**: unusual (Llama does not use it). I did not change it because it changes the logged results; **I recommend `--label_smoothing 0` for pretrain** (the `pretrain_nano` preset already does this).
- **Balance Bias on softmax probabilities** (not logits/sigmoid as in DeepSeek-V3): it works, but its sensitivity depends on E; `router_bias_update_rate` needs to be calibrated experimentally.
- Known gaps compared to production Llama 3 that I did not add (features/rebuilding): a preallocated static KV-cache (the current one uses `torch.cat` per token), merging w1/w3 into a single matmul (changes weight names), Expert/Tensor Parallelism and FSDP, chunked Cross-Entropy for large vocabularies, skipping padding tokens in the expert computation.

## What Has Not Been Verified (Honestly)
1. **No PyTorch code was run.** What was actually run: (a) 16 tests in `test_rope_freqs.py` ✔ + the logical `test_params` ✔; (b) `py_compile` of all files; (c) importing the package with a fake torch to catch name/import errors; (d) a "shadow" numpy verification of the **logic** of the algorithms (expert dispatch ordering/inversion, cache mask, GQA head mapping, RoPE equivalence with Meta/HF, loss normalization) — this verifies the idea, not the code itself.
2. **The `test_reference.py` tests (26) were not run** and I did not see their result. A bug in the test itself is possible (one failing may be a test error and not a model error; for example, one test failed for me because of a strict exact-equality check in the numpy version and I fixed it).
3. **Numerical reference** for RoPE/YaRN/Llama3: the references are transcribed from the published definitions (and from my memory for HF) and are not compared against the transformers library itself (not available here).
4. **Performance and memory were not measured.** The benefits of `enable_gqa` depend on the backend (Flash requires CUDA + fp16/bf16; otherwise it may fall back to an internal copy). The benefit of the MoE rewrite is determinism and fewer kernels; **I do not claim** a speedup or memory saving without a benchmark.
5. Bit-for-bit initialization equivalence with the old version is based on traversal-order analysis + a test that was not run.
6. The compatibility of `GPT._apply` with `torch.compile` / DDP / FSDP has not been tried.
7. The effectiveness of YaRN/llama3/NTK at **actually extending the context** requires training and evaluation (perplexity on long context); only the correctness of the formulas was verified.
8. Fixes (9) and (10) in `trainer.py` were not tried in actual training (even `quickstart.sh` was not run).

## Recommended Steps Before Costly Training
```bash
pip install -r requirements-dev.txt && pytest tests -v        # 1) all tests
python tools/model_stats.py --model tiny_moe --verify          # 2) parameter count match
bash scripts/quickstart.sh                                     # 3) full smoke test on CPU
# 4) compare once: loss with/without layers.NATIVE_GQA, and old/new MoE speed on your hardware
```
Context extension (example, after pretraining with a 1024 context):
```bash
python train.py --mode pretrain --init_from runs/pre/best.pt --model small_moe --data long.bin \
  --max_seq_len 4096 --rope_scaling yarn --rope_scaling_factor 4 --rope_original_max_seq_len 1024 --lr 1e-4
```
