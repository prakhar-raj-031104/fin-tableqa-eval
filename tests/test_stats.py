import math

import pytest

from finqa_eval.stats import bootstrap_ci, chi_square_uniform, cluster_bootstrap_ci, mcnemar_exact, mcnemar_from_pairs


def test_bootstrap_degenerate_cases():
    assert bootstrap_ci([1.0] * 50) == (1.0, 1.0, 1.0)
    assert bootstrap_ci([0.0] * 50) == (0.0, 0.0, 0.0)
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def test_bootstrap_known_case():
    # 50/100 correct: normal-approx 95% CI is 0.5 +/- 1.96*0.05 = [0.402, 0.598]
    mean, lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50, n_boot=5000, seed=1)
    assert mean == 0.5
    assert lo == pytest.approx(0.402, abs=0.02)
    assert hi == pytest.approx(0.598, abs=0.02)
    assert bootstrap_ci([1.0] * 50 + [0.0] * 50, seed=3) == bootstrap_ci([1.0] * 50 + [0.0] * 50, seed=3)


def test_cluster_bootstrap_mean():
    mean, lo, hi = cluster_bootstrap_ci([[1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 1, 0]])
    assert mean == pytest.approx(0.5)
    assert lo <= mean <= hi


def test_mcnemar_known_tables():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 5) == pytest.approx(2 * 0.5**5)  # 0.0625
    # b=1, c=9: 2 * (C(10,0)+C(10,1)) / 2^10 = 22/1024
    assert mcnemar_exact(1, 9) == pytest.approx(22 / 1024)
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)


def test_mcnemar_from_pairs():
    a = [True, True, False, False, True]
    b = [True, False, False, True, False]
    res = mcnemar_from_pairs(a, b)
    assert (res["only_a"], res["only_b"], res["n"]) == (2, 1, 5)
    assert res["p_value"] == pytest.approx(1.0)


def test_chi_square_uniform():
    assert chi_square_uniform([25, 25, 25, 25])["p_value"] == pytest.approx(1.0)
    res = chi_square_uniform([40, 20, 20, 20])  # chi2 = (225+25*3)/25 = 12
    assert res["chi2"] == pytest.approx(12.0)
    assert res["p_value"] == pytest.approx(0.00738, abs=1e-4)
