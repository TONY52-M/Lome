import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cybersec_lm.config import list_presets, load_model_config
from cybersec_lm.params import count_params


def test_all_presets_load_and_active_le_total():
    for n in list_presets():
        cfg = load_model_config(n)
        p = count_params(cfg)
        assert p["active"] <= p["total"]
        if cfg.n_experts:
            assert p["active"] < p["total"]


def test_dense_base_matches_original_size():
    assert count_params(load_model_config("dense_base"))["total"] == 49_947_136
