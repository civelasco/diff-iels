"""
Shared fixtures for the test suite. pytest loads this file automatically
before collecting the tests in this folder; it is never imported directly.
"""
import pytest
import torch
from physics import Config, ElectronModulator

@pytest.fixture
def make_model():
    """
    Factory fixture: returns a function that builds (model, alpha0)

    The default gives a small problem (L = 11, 8 segments, ~0.3 s per gradient
    check): a weak field keeps the sideband truncation small and a coarse grid
    keeps the segment count low. That is enough for checks that compare two 
    computations on the *same* discretization, such as autograd against finite
    differences. It is not converged, so it is not for checks against physics.
    """
    def _make(field=2e-3, beta_target=1e-2, points_per_rayleigh=4,
              distance=0.0, use_gouy=True):
        cfg = Config(frequency1=1.0, numerical_aperture=0.01,
                     beta_target=beta_target, points_per_rayleigh=points_per_rayleigh)
        model = ElectronModulator(cfg, 31e3, field, 0.5, distance, 
                                  use_gouy=use_gouy)
        alpha0 = torch.zeros((model.L, model.L), dtype=torch.complex128)
        alpha0[model.lmax, model.lmax] = 1.0 # the incident electron has no sidebands
        return model, alpha0
    return _make
