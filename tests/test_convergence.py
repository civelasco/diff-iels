"""
Grid convergence of the interaction, through single_test() and sweep_test()
in src/convergence_test.py

The fast tests run the module with a weaker field (L = 11 instead of 21),
where successive DOC changes shrink cleanly with the point density. The slow
test checks the density used in example.ipynb at the script's own parameters.
The width of the interaction window is checked separately, by the slow test 
in test_pinem.py.
"""
import numpy as np
import pytest
import convergence_test

@pytest.fixture
def weak_field(monkeypatch):
    # every function in convergence_test reads the module-level field_init,
    # so one setattr runs the whole module with a weaker field. monkeypatch
    # puts the original value back after the test.
    monkeypatch.setattr(convergence_test, "field_init", 0.08)


def test_density_converges_at_second_order(weak_field):
    # the midpoint rule has error ~h**2, so each doubling of the point density
    # should shrink the change in DOC by ~4: an observed order close to 2
    d = convergence_test.reference_distance()
    runs = [convergence_test.single_test(1e-3, pts, d) for pts in (8, 16, 32, 64)]
    deltas = np.abs(np.diff([r["doc"] for r in runs]))
    orders = np.log2(deltas[:-1] / deltas[1:])
    assert np.all((orders > 1.5) & (orders < 2.5)), f"observed orders {orders}"
    # the sideband truncation holds at every density
    assert max(r["edge"] for r in runs) < 1e-8

def test_sweep_reports_first_plateau(weak_field):
    d = convergence_test.reference_distance()
    results, deltas, plateau = convergence_test.sweep_test(
        "density weak field", "points_per_rayleigh", [8, 16, 32, 64],
        make_cfg=lambda k: (1e-3, k), prop_dist_mm=d, tol=2e-3)
    assert deltas[0] is None    # nothing to compare the first run to
    # |dDoc| = 3.8e-3, 1.1e-3, 2.6e-4: the first change below 2e-3 is at 32
    assert plateau == 32

@pytest.mark.slow
def test_notebook_density_is_converged():
    # example.ipynb uses 64 points per Rayleigh range with beta_target = 1e-4
    # Doubling it must change DOC_1 by less than the script's tolerance (~19 s)
    d = convergence_test.reference_distance()
    coarse = convergence_test.single_test(1e-4, 64, d)
    fine   = convergence_test.single_test(1e-4, 128, d)
    assert abs(fine["doc"] - coarse["doc"]) < convergence_test.tolerance

