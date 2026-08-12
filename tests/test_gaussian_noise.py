import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codes"))

from data import GaussianNoiseDataset, resolve_client_gaussian_noise_levels


class GaussianNoiseDatasetTests(unittest.TestCase):
    def test_zero_level_preserves_image(self):
        images = torch.ones(1, 1, 2, 2)
        labels = torch.tensor([3])
        dataset = GaussianNoiseDataset(
            TensorDataset(images, labels),
            noise_level=0.0,
        )

        image, label = dataset[0]
        self.assertTrue(torch.equal(image, images[0]))
        self.assertEqual(label.item(), 3)

    def test_positive_level_adds_seeded_gaussian_noise(self):
        images = torch.zeros(1, 1, 2, 2)
        labels = torch.tensor([1])
        dataset = GaussianNoiseDataset(
            TensorDataset(images, labels),
            noise_level=0.5,
        )

        torch.manual_seed(7)
        image, _ = dataset[0]
        torch.manual_seed(7)
        expected = torch.randn_like(images[0]) * 0.5
        self.assertTrue(torch.allclose(image, expected))

    def test_noise_is_resampled_on_each_access(self):
        images = torch.zeros(1, 1, 2, 2)
        labels = torch.tensor([1])
        dataset = GaussianNoiseDataset(
            TensorDataset(images, labels),
            noise_level=0.5,
        )

        first, _ = dataset[0]
        second, _ = dataset[0]
        self.assertFalse(torch.equal(first, second))

    def test_levels_must_match_client_count(self):
        with self.assertRaises(ValueError):
            resolve_client_gaussian_noise_levels([0.0, 0.1], n_clients=3)

    def test_levels_must_be_between_zero_and_one(self):
        with self.assertRaises(ValueError):
            resolve_client_gaussian_noise_levels([0.0, 1.1], n_clients=2)

    def test_missing_levels_default_to_zero(self):
        self.assertEqual(
            resolve_client_gaussian_noise_levels(None, n_clients=3),
            [0.0, 0.0, 0.0],
        )


if __name__ == "__main__":
    unittest.main()
