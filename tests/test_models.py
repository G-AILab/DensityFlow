"""Tests for ClassifierNet, GeneratorNet adjoint gradients, and EMA."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from densityflow.models.classifiers import (
    ClassifierNet,
    ClassifierNetLite,
    nod_score,
    predict_proba,
)
from densityflow.models.ema import EMA
from densityflow.models.generator import GeneratorNet


class TestModels(unittest.TestCase):
    def test_classifiers_and_nod_score(self) -> None:
        x = torch.randn(8, 2)
        c1 = ClassifierNet(x_dim=2, y_dim=3, hid=32)
        c2 = ClassifierNetLite(x_dim=2, y_dim=3, hid=32)

        self.assertEqual(c1(x).shape, (8, 3))
        self.assertEqual(c2(x).shape, (8, 3))
        self.assertEqual(c1(x[0]).shape, (1, 3))
        self.assertEqual(nod_score(c1, x).shape, (8,))

        # predict_proba must preserve training mode
        c1.eval()
        probs = predict_proba(c1, x.numpy(), device=torch.device("cpu"))
        self.assertEqual(probs.shape, (8, 3))
        self.assertFalse(c1.training)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

        c1.train()
        _ = predict_proba(c1, x.numpy(), device=torch.device("cpu"))
        self.assertTrue(c1.training)

    def test_generator_adjoint_gradients_reach_v_net_and_emb(self) -> None:
        torch.manual_seed(0)
        G = GeneratorNet(x_dim=2, y_dim=2, hid=32, emb_dim=8, clamp_x=3.0)
        x = torch.randn(10, 2)
        y_tar = torch.randint(0, 2, (10,))

        x_tar, path_cost = G(x, y_tar)
        self.assertEqual(x_tar.shape, (10, 2))
        self.assertEqual(path_cost.shape, (10,))

        loss = x_tar.pow(2).mean() + path_cost.mean()
        loss.backward()

        self.assertIsNotNone(G.emb.weight.grad, "Adjoint gradient did not reach G.emb.weight")
        self.assertGreater(float(G.emb.weight.grad.norm().item()), 0.0)

        v_grad_norm = sum(
            float(p.grad.norm().item()) for p in G.v_net.parameters() if p.grad is not None
        )
        self.assertGreater(v_grad_norm, 0.0)

    def test_ema_warmup_and_context_manager(self) -> None:
        model = ClassifierNetLite(x_dim=2, y_dim=3, hid=16)
        ema = EMA(model, decay=0.999)

        # Warmup decay at step 1 should be much smaller than 0.999
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        ema.update()
        self.assertLess(ema.current_decay, 0.5)

        raw_snapshot = {k: v.clone() for k, v in model.state_dict().items()}
        with ema.average_parameters():
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, ema.shadow[k]))

        # After exiting context manager, raw weights must be restored
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, raw_snapshot[k]))

        ema.save_current_shadow_as_best(0.5, force=True)
        self.assertTrue(ema.apply_best_shadow())


if __name__ == "__main__":
    unittest.main()
