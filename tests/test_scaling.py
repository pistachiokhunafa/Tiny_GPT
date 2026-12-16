import numpy as np
import pytest

from src.analysis.scaling import bootstrap_alpha, fit_power_law, power_law
from src.model.gpt import GPT, GPTConfig

TABLE = {"xs": (128, 2, 4), "s": (160, 4, 5), "m": (192, 6, 6), "l": (256, 6, 8), "xl": (384, 6, 6), "xxl": (512, 8, 8)}


@pytest.mark.parametrize("size", list(TABLE))
def test_param_count_matches_formula(size):
    d, L, H = TABLE[size]
    n = GPT(GPTConfig(d_model=d, n_layers=L, n_heads=H, ctx_len=256)).num_params()
    formula = 12 * L * d * d
    assert abs(n - formula) / formula < 0.05, (size, n, formula)


def test_fit_recovers_alpha_from_synthetic_data():
    N = np.array([0.4e6, 1.2e6, 2.7e6, 4.7e6, 10.6e6, 25.2e6])
    a, alpha, c = 1.3, 0.35, 1.05
    L = power_law(N / 1e6, a, alpha, c)
    fa, falpha, fc = fit_power_law(N, L)
    assert falpha == pytest.approx(alpha, rel=1e-3) and fc == pytest.approx(c, rel=1e-3)
    # with a little noise, alpha stays close and the bootstrap interval contains the truth
    rng = np.random.default_rng(0)
    Ln = L + rng.normal(0, 0.003, len(L))
    assert fit_power_law(N, Ln)[1] == pytest.approx(alpha, abs=0.05)
    boots, _ = bootstrap_alpha(N, Ln, reps=300)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    assert lo <= alpha <= hi
