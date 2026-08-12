import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codes"))

from layerwise_cosine import (
    cosine_distance,
    cosine_similarity,
    fedre_reconstruction_loss,
    gradient_l2_distance,
    mixed_gradient_matching_loss,
    original_relative_parameter_mse,
    reconstruction_gradient_matching_loss,
    update_diagnostics,
)


class ReconstructionLossTests(unittest.TestCase):
    def test_identical_updates_have_similarity_one(self):
        a = torch.tensor([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(cosine_similarity(a, a).item(), 1.0, places=6)
        self.assertAlmostEqual(cosine_distance(a, a).item(), 0.0, places=6)

    def test_orthogonal_updates_have_distance_one(self):
        a = torch.tensor([1.0, 0.0])
        b = torch.tensor([0.0, 1.0])
        self.assertAlmostEqual(cosine_similarity(a, b).item(), 0.0, places=6)
        self.assertAlmostEqual(cosine_distance(a, b).item(), 1.0, places=6)

    def test_opposite_updates_have_distance_two(self):
        a = torch.tensor([1.0, -2.0])
        b = -a
        self.assertAlmostEqual(cosine_similarity(a, b).item(), -1.0, places=6)
        self.assertAlmostEqual(cosine_distance(a, b).item(), 2.0, places=6)

    def test_positive_scaling_preserves_cosine_similarity(self):
        a = torch.tensor([3.0, 0.0, 0.0, 3.0])
        b = torch.tensor([1.0, 0.0, 0.0, 1.0])
        self.assertAlmostEqual(cosine_similarity(a, b).item(), 1.0, places=6)
        self.assertAlmostEqual(cosine_distance(a, b).item(), 0.0, places=6)

    def test_two_zero_updates_are_exact_match(self):
        a = torch.zeros(4)
        self.assertAlmostEqual(cosine_similarity(a, a).item(), 1.0, places=6)
        self.assertAlmostEqual(cosine_distance(a, a).item(), 0.0, places=6)

    def test_one_zero_update_has_similarity_zero(self):
        a = torch.zeros(4)
        b = torch.ones(4)
        self.assertAlmostEqual(cosine_similarity(a, b).item(), 0.0, places=6)
        self.assertAlmostEqual(cosine_distance(a, b).item(), 1.0, places=6)

    def test_gradient_l2_distance_uses_full_update(self):
        value = gradient_l2_distance(
            torch.tensor([0.0, 0.0, 10.0]),
            torch.tensor([3.0, 4.0, 10.0]),
        )
        self.assertAlmostEqual(value.item(), 5.0, places=6)

    def test_mixed_loss_applies_configured_weights(self):
        a = torch.tensor([1.0, 0.0, 1.0, 0.0])
        b = torch.tensor([0.0, 1.0, 0.0, 1.0])
        value = mixed_gradient_matching_loss(
            a,
            b,
            cosine_weight=0.25,
            l2_weight=0.75,
        )
        self.assertAlmostEqual(value.item(), 1.75, places=6)

    def test_mixed_loss_can_disable_either_component(self):
        a = torch.tensor([3.0, 0.0, 0.0, 3.0])
        b = torch.tensor([1.0, 0.0, 0.0, 1.0])
        cosine_only = mixed_gradient_matching_loss(
            a,
            b,
            cosine_weight=1.0,
            l2_weight=0.0,
        )
        l2_only = mixed_gradient_matching_loss(
            a,
            b,
            cosine_weight=0.0,
            l2_weight=1.0,
        )
        self.assertAlmostEqual(cosine_only.item(), 0.0, places=6)
        self.assertAlmostEqual(l2_only.item(), 2.0 * (2.0 ** 0.5), places=6)

    def test_mixed_loss_rejects_invalid_weights(self):
        a = torch.zeros(4)
        with self.assertRaises(ValueError):
            mixed_gradient_matching_loss(
                a,
                a,
                cosine_weight=0.0,
                l2_weight=0.0,
            )
        with self.assertRaises(ValueError):
            mixed_gradient_matching_loss(
                a,
                a,
                cosine_weight=-1.0,
                l2_weight=1.0,
            )

    def test_cosine_and_mixed_gradients_are_finite(self):
        a = torch.tensor([1.0, 0.5, -0.5, 1.0], requires_grad=True)
        b = torch.tensor([0.5, 1.0, 1.0, -0.5])
        value = mixed_gradient_matching_loss(
            a,
            b,
            cosine_weight=0.7,
            l2_weight=0.3,
        )
        gradient = torch.autograd.grad(value, a)[0]
        self.assertTrue(torch.isfinite(gradient).all())

    def test_loss_mode_switch_selects_plain_cosine(self):
        a = torch.tensor([3.0, 0.0, 0.0, 3.0])
        b = torch.tensor([1.0, 0.0, 0.0, 1.0])
        value = reconstruction_gradient_matching_loss(a, b, mode="cosine")
        self.assertAlmostEqual(value.item(), 0.0, places=6)

    def test_loss_mode_switch_selects_cosine_l2(self):
        a = torch.tensor([3.0, 0.0, 0.0, 3.0])
        b = torch.tensor([1.0, 0.0, 0.0, 1.0])
        value = reconstruction_gradient_matching_loss(
            a,
            b,
            mode="cosine_l2",
            cosine_weight=0.0,
            l2_weight=1.0,
        )
        self.assertAlmostEqual(value.item(), 2.0 * (2.0 ** 0.5), places=6)

    def test_loss_mode_switch_rejects_unknown_mode(self):
        a = torch.zeros(4)
        with self.assertRaises(ValueError):
            reconstruction_gradient_matching_loss(a, a, mode="unknown")

    def test_original_relative_mse_matches_fedre_formula(self):
        starting = torch.zeros(4)
        target = torch.tensor([1.0, 0.0, 0.0, 1.0])
        final = torch.tensor([3.0, 0.0, 0.0, 3.0])
        value = original_relative_parameter_mse(final, starting, target)
        self.assertAlmostEqual(value.item(), 4.0, places=6)

    def test_fedre_switch_selects_original_relative_mse(self):
        starting = torch.zeros(4)
        target = torch.tensor([1.0, 0.0, 0.0, 1.0])
        final = torch.tensor([3.0, 0.0, 0.0, 3.0])
        value = fedre_reconstruction_loss(
            final,
            starting,
            target,
            mode="original_relative_mse",
            cosine_weight=0.0,
            l2_weight=0.0,
        )
        self.assertAlmostEqual(value.item(), 4.0, places=6)

    def test_update_diagnostics_return_l2_and_cosine_similarity(self):
        starting = torch.zeros(4)
        target = torch.tensor([1.0, 0.0, 0.0, 1.0])
        final = torch.tensor([3.0, 0.0, 0.0, 3.0])
        diagnostics = update_diagnostics(final, starting, target)
        self.assertAlmostEqual(
            diagnostics["l2_distance"].item(),
            2.0 * (2.0 ** 0.5),
            places=6,
        )
        self.assertAlmostEqual(
            diagnostics["cosine_similarity"].item(),
            1.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
