"""
Unit tests for CouplingsModel numerical stability and independent model inference.
"""

import warnings
from unittest import TestCase

import numpy as np
from scipy.special import softmax

from evcouplings.couplings.model import CouplingsModel


def _make_stub_model(f_i, N_eff, lambda_h=0.01, dtype=np.float64):
    """Create a minimal CouplingsModel for testing to_independent_model."""
    model = object.__new__(CouplingsModel)
    model.L, model.num_symbols = f_i.shape
    model.f_i = np.asarray(f_i, dtype=dtype)
    model.N_eff = dtype(N_eff)
    model.lambda_h = dtype(lambda_h)
    model.h_i = np.zeros((model.L, model.num_symbols), dtype=dtype)
    model.J_ij = np.ones(
        (model.L, model.L, model.num_symbols, model.num_symbols), dtype=dtype
    )
    model._reset_precomputed()
    return model


class TestCouplingsModel(TestCase):

    def test_to_independent_model_well_conditioned(self):
        """Standard normalized frequencies converge accurately and zero J_ij."""
        q = 20
        f_conserved = np.full(q, 0.001)
        f_conserved[0] = 1.0 - 0.001 * (q - 1)
        f_diverse = np.linspace(1.0, q, q)
        f_diverse /= f_diverse.sum()
        f_i = np.vstack([f_conserved, f_diverse])

        model = _make_stub_model(f_i, N_eff=1000.0, lambda_h=0.01)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            indep = model.to_independent_model()

        self.assertEqual(caught, [])
        self.assertTrue(np.all(np.isfinite(indep.h_i)))
        self.assertTrue(np.all(indep.J_ij == 0))
        # Original model must remain unchanged
        self.assertTrue(np.all(model.J_ij == 1))

        for i in range(model.L):
            grad = (
                model.N_eff * (softmax(indep.h_i[i]) - f_i[i])
                + 2.0 * model.lambda_h * indep.h_i[i]
            )
            self.assertLess(np.linalg.norm(grad), 1e-4)

        # Higher frequency symbols should receive larger field parameters
        self.assertEqual(np.argmax(indep.h_i[0]), 0)
        self.assertTrue(np.all(np.diff(indep.h_i[1]) > 0))

    def test_to_independent_model_overflow_stability(self):
        """
        Regression test for issue #339: large positive field values (above
        float64 exp overflow threshold ~709.78) must not overflow np.exp or
        produce NaN gradients in _log_post/_gradient.
        """
        q = 20
        # Exact optimum satisfies mean(h*) = N_eff * (sum(f_i) - 1) / (2 * lambda_h * q) = 1250.0
        f_i = np.full((1, q), 1.05 / q)
        model = _make_stub_model(f_i, N_eff=10000.0, lambda_h=0.01)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            indep = model.to_independent_model()

        self.assertEqual(caught, [])
        self.assertTrue(np.all(np.isfinite(indep.h_i)))
        expected_h = np.full(q, 1250.0)
        np.testing.assert_allclose(indep.h_i[0], expected_h, rtol=1e-6, atol=1e-6)

        grad = (
            model.N_eff * (softmax(indep.h_i[0]) - f_i[0])
            + 2.0 * model.lambda_h * indep.h_i[0]
        )
        self.assertLess(np.linalg.norm(grad), 1e-6)

    def test_to_independent_model_underflow_stability(self):
        """
        Large negative field values (below float64 exp underflow threshold)
        must not cause log(0) or 0/0 NaN gradients in _log_post/_gradient.
        """
        q = 20
        # Exact optimum satisfies mean(h*) = N_eff * (sum(f_i) - 1) / (2 * lambda_h * q) = -6250.0
        f_i = np.full((1, q), 0.5 / q)
        model = _make_stub_model(f_i, N_eff=5000.0, lambda_h=0.01)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            indep = model.to_independent_model()

        self.assertEqual(caught, [])
        self.assertTrue(np.all(np.isfinite(indep.h_i)))
        expected_h = np.full(q, -6250.0)
        np.testing.assert_allclose(indep.h_i[0], expected_h, rtol=1e-6, atol=1e-6)

        grad = (
            model.N_eff * (softmax(indep.h_i[0]) - f_i[0])
            + 2.0 * model.lambda_h * indep.h_i[0]
        )
        self.assertLess(np.linalg.norm(grad), 1e-6)
