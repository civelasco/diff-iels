"""
The propagation against the closed-form PINEM ladder, through 
pinem_limit_test() in src/pinem_limit_test.py (Gouy phase off,
phase-matched, non-recoil limit).

The two errors it returns do different jobs:
    err_grid    Bessel argument from the model's own window and quadrature. Tests
                the propagation alone, so it holds tightly on any grid.
    err         Bessel argument from the infinite-window integral pi*zR.
                Also tests that the window is wide enough, so it needs the 
                full-resolution settings and a looser tolerance.
"""
import pytest
from pinem_limit_test import pinem_limit_test


@pytest.mark.parametrize("field", [0.08,0.15], ids=["weak", "strong"])
def test_propagation_reproduces_pinem_ladder(field):
    # coarse grid and narrow window: fast, and fine for err_grid
    r = pinem_limit_test(field=field, points_per_rayleigh=16,
                         beta_target=1e-3, verbose=False)
    # preconditions: the closed form applies to this case
    assert r["recoil_phase"] < 1e-2, "not in the non-recoil limit"
    assert r["leak_off"] < 1e-5, "population left the anti-diagonal"
    assert r["err_grid"] < 1e-5


@pytest.mark.slow
def test_default_window_matches_infinite_extent():
    # the script's defaults, as quoted in the README (~12 s)
    r = pinem_limit_test(verbose=False)
    assert r["window_fraction"] > 0.98
    assert r["err"] < 1e-2
    assert r["err_grid"] < 1e-5

