import numpy as np
import torch
import torch.nn.functional as F

from maat.config import ModelConfig
from maat.gradient import interval_attribution
from maat.model import GPT
from maat.probe import MINK_FRAC, ProbeEvaluator, reduce_stats, token_stats

CFG = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=2, seq_len=12, ffn_dim=48)


def test_token_stats_match_reference():
    torch.manual_seed(0)
    m = GPT(CFG).eval()
    x = torch.randint(0, 64, (3, 13))
    t = token_stats(m, x, torch.float32)
    logp = F.log_softmax(m(x[:, :-1]).float(), -1)
    nll = -logp.gather(-1, x[:, 1:, None]).squeeze(-1)
    assert torch.allclose(t["nll"], nll, atol=1e-5)
    mu = (logp.exp() * logp).sum(-1)
    assert torch.allclose(t["ent"], -mu, atol=1e-5)
    red = reduce_stats(t)
    k = int(MINK_FRAC * 12)
    assert torch.allclose(red["mink"], nll.sort(1, descending=True).values[:, :k].mean(1), atol=1e-5)


def test_evaluator_padding_is_invisible():
    torch.manual_seed(0)
    m = GPT(CFG)
    rows = np.random.default_rng(0).integers(0, 64, size=(10, 13))
    ev = ProbeEvaluator(m, rows, torch.device("cpu"), 4, torch.float32)
    ids, a = ev(np.array([3, 1, 7]))
    _, b = ev(np.array([3]))
    assert ids.tolist() == [3, 1, 7]
    assert np.allclose(a[0], b[0], atol=1e-4)
    assert m.training


def test_causal_mask():
    torch.manual_seed(0)
    m = GPT(CFG).eval()
    x = torch.randint(0, 64, (1, 12))
    y = x.clone()
    y[0, -1] = (y[0, -1] + 1) % 64
    with torch.no_grad():
        assert torch.allclose(m(x)[0, :-1], m(y)[0, :-1], atol=1e-5)


def test_attribution_first_order_matches_small_step():
    torch.manual_seed(0)
    m = GPT(CFG)
    a = {k: v.clone() for k, v in m.state_dict().items()}
    b = {k: v + 1e-4 * torch.randn_like(v) for k, v in a.items()}
    rows = np.random.default_rng(0).integers(0, 64, size=(4, 13))
    df = interval_attribution(CFG, a, b, rows, torch.device("cpu"), batch=2)
    assert np.allclose(df["first_order"], df["actual"], rtol=0.05, atol=1e-6)
