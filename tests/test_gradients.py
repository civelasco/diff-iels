"""
Autograd against central finite differences, through gradient_test() in
src/gradient_test.py. The fast tests use a small problem; the slow one 
repeats the check run in example.ipynb at full resolution.
"""
import pytest
import torch
from gradient_test import gradient_test

TRAINABLE = {"log_electric", "log_fr_diff", "log_kinetic", "log_distance"}


@pytest.mark.parametrize("use_gouy", [True,False], ids=["gouy","no_gouy"])
def test_autograd_matches_finite_differences(make_model, use_gouy):
    model, alpha0 = make_model(use_gouy=use_gouy)
    results = gradient_test(model, alpha0, eps=1e-4, rtol=1e-3,
                            print_test=False)
    # gradient_test only checks parameters with requires_grad, so make sure none
    # of the four was skipped.
    assert set(results) == TRAINABLE


def test_check_catches_a_wrong_gradient(make_model):
    # negative control: corrupt one gradient and make sure the check notices.
    # The hook doubles the gradient during backward(), the finite differences
    # never call backward(), so they are unaffected.
    model, alpha0 = make_model()
    model.log_electric.register_hook(lambda g: 2*g)
    with pytest.raises(AssertionError, match="log_electric"):
        gradient_test(model, alpha0, print_test=False)


def test_disconnected_parameter_is_reported(make_model):
    model, alpha0 = make_model()
    model.unused  = torch.nn.Parameter(torch.zeros((),dtype=torch.float64))
    with pytest.raises(RuntimeError, match="unused"):
        gradient_test(model, alpha0, print_test=False)


def test_model_is_left_unchanged(make_model):
    model, alpha0 = make_model()
    before = {nm: p.item() for nm, p in model.named_parameters()}
    gradient_test(model, alpha0, print_test=False)
    after = {nm: p.item() for nm, p in model.named_parameters()}
    assert after == before     # exact fill_(x0) restores bits
    assert all(p.grad is None for p in model.parameters())


def test_parameter_restored_after_an_error(make_model,monkeypatch):
    model, alpha0 = make_model()
    forward, calls = model.forward, []

    def failing_forward(alpha):
        calls.append(alpha)
        if len(calls) == 2: # call 1: the backward pass, call 2: first FD step
            raise RuntimeError("simulated failure")
        return forward(alpha)
    
    monkeypatch.setattr(model, "forward", failing_forward)
    with pytest.raises(RuntimeError, match="simulated failure"):
        gradient_test(model, alpha0, print_test=False)
    assert model.log_electric.item() == 0.0 # back at its initial value


@pytest.mark.slow
def test_autograd_matches_finite_differences_full(make_model):
    # same model and tolerances as the gradient check in example.ipynb (~7 min)
    model, alpha0 = make_model(field=8e-3, beta_target=1e-4,
                               points_per_rayleigh=64, distance=1.0)
    results = gradient_test(model, alpha0, eps=5e-4, rtol=1e-4,
                            print_test=False)
    assert set(results) == TRAINABLE
