import os, sys
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cybersec_lm.config import ModelConfig
from cybersec_lm.model import GPT
from cybersec_lm.params import count_params
from cybersec_lm.generation import GenerationConfig, generate_tokens


def tiny(**kw):
    base = dict(vocab_size=100, d_model=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_hidden=128,
                max_seq_len=64, n_experts=4, top_k=2, moe_ffn_hidden=64, n_shared_experts=1,
                first_dense_layers=1)
    base.update(kw)
    return ModelConfig(**base).validate()


@pytest.mark.parametrize("kw", [{}, {"n_experts": 0, "n_kv_heads": 4}, {"tie_embeddings": False},
                                {"n_shared_experts": 0, "moe_layer_interval": 2}])
def test_param_formula_matches_model(kw):
    cfg = tiny(**kw)
    assert GPT(cfg).num_params() == count_params(cfg)["total"]


def test_forward_aux_and_backward():
    m = GPT(tiny()); x = torch.randint(0, 100, (2, 16))
    logits, _, aux = m(x, return_aux=True)
    assert logits.shape == (2, 16, 100) and len(aux["expert_counts"]) == 2
    (logits.mean() + aux["lb_loss"] + aux["z_loss"]).backward()
    assert m.blocks[1].ffn.router.gate.weight.grad is not None
    assert float(aux["expert_counts"][0].sum()) == 2 * 16 * 2   # tokens * top_k


def test_kv_cache_matches_full_forward():
    m = GPT(tiny()).eval(); x = torch.randint(0, 100, (1, 12))
    full, _ = m(x)
    _, past = m(x[:, :8], use_cache=True)
    for t in range(8, 12):
        out, past = m(x[:, t:t + 1], past=past, start_pos=t, use_cache=True)
    assert torch.allclose(out[0, -1], full[0, -1], atol=1e-4)


def test_grad_checkpointing_same_loss():
    m = GPT(tiny()); x = torch.randint(0, 100, (2, 16)); m.train()
    torch.manual_seed(0); l1 = m(x)[0].sum()
    m.set_grad_checkpointing(True)
    torch.manual_seed(0); l2 = m(x)[0].sum()
    assert torch.allclose(l1, l2, atol=1e-3)
    l2.backward()


def test_balance_bias_moves_toward_underloaded():
    m = GPT(tiny(router_bias_update_rate=0.1))
    c = [torch.tensor([10., 0., 5., 5.])] * 2
    m.update_balance_bias(c)
    b = m.blocks[1].ffn.router.balance_bias
    assert b[1] > 0 and b[0] < 0


def test_generate_streams_tokens():
    m = GPT(tiny()).eval()
    toks = list(generate_tokens(m, [1, 2, 3], GenerationConfig(max_new_tokens=5, seed=0), eos_id=-1))
    assert len(toks) == 5
