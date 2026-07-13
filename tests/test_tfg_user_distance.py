"""Tests for user-specified atom distance restraints in TFG."""

import unittest

import numpy as np
import torch
from biotite.structure import AtomArray

from protenix.data.inference.tfg_distance_featurizer import (
    featurize_tfg_distances,
)
from protenix.tfg.potentials import UserDistancePotential


def _distance_feats(
    lower: float = 3.0, upper: float = 5.0
) -> dict[str, torch.Tensor]:
    return {
        "user_distance_index": torch.tensor([[0], [1]], dtype=torch.long),
        "user_distance_lower_bound": torch.tensor([lower]),
        "user_distance_upper_bound": torch.tensor([upper]),
    }


class TestUserDistancePotential(unittest.TestCase):
    def setUp(self):
        self.potential = UserDistancePotential()

    def test_energy_and_gradient_are_zero_inside_interval(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        energy, grad = self.potential.energy_and_grad(coords, _distance_feats())
        self.assertEqual(energy.item(), 0.0)
        self.assertTrue(torch.equal(grad, torch.zeros_like(coords)))

    def test_gradient_points_toward_interval(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
        energy, grad = self.potential.energy_and_grad(coords, _distance_feats())
        self.assertAlmostEqual(energy.item(), 2.0)
        self.assertLess(grad[0, 0].item(), 0.0)
        self.assertGreater(grad[1, 0].item(), 0.0)

    def test_analytic_gradient_matches_finite_difference(self):
        coords = torch.tensor([[0.2, 0.1, 0.0], [6.0, -0.3, 0.4]])
        _, grad = self.potential.energy_and_grad(coords, _distance_feats())
        eps = 1e-4
        numeric = torch.zeros_like(coords)
        for atom_i in range(coords.shape[0]):
            for axis_i in range(3):
                plus = coords.clone()
                minus = coords.clone()
                plus[atom_i, axis_i] += eps
                minus[atom_i, axis_i] -= eps
                numeric[atom_i, axis_i] = (
                    self.potential.energy(plus, _distance_feats())
                    - self.potential.energy(minus, _distance_feats())
                ) / (2 * eps)
        torch.testing.assert_close(grad, numeric, atol=3e-3, rtol=3e-3)

    def test_projection_moves_distance_into_interval(self):
        coords = torch.tensor([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
        projected = coords + self.potential.project(coords, _distance_feats())
        distance = torch.linalg.norm(projected[0] - projected[1])
        self.assertAlmostEqual(distance.item(), 5.0, places=5)

    def test_empty_restraints_are_noop_for_batches(self):
        coords = torch.randn(2, 4, 3)
        feats = {
            "user_distance_index": torch.empty((2, 0), dtype=torch.long),
            "user_distance_lower_bound": torch.empty(0),
            "user_distance_upper_bound": torch.empty(0),
        }
        energy, grad = self.potential.energy_and_grad(coords, feats)
        torch.testing.assert_close(energy, torch.zeros(2))
        torch.testing.assert_close(grad, torch.zeros_like(coords))
        torch.testing.assert_close(
            self.potential.project(coords, feats), torch.zeros_like(coords)
        )


class TestTFGDistanceFeaturizer(unittest.TestCase):
    def setUp(self):
        atom_array = AtomArray(4)
        atom_array.label_entity_id = np.array(["1", "1", "2", "2"])
        atom_array.copy_id = np.array([1, 1, 1, 1])
        atom_array.res_id = np.array([1, 1, 1, 1])
        atom_array.atom_name = np.array(["C1", "O1", "N1", "C2"])
        self.atom_array = atom_array
        self.sequences = [
            {"ligand": {"atom_map_to_atom_name": {7: "O1"}}},
            {"ligand": {"atom_map_to_atom_name": {4: "N1"}}},
        ]

    def test_maps_named_and_integer_atoms_to_global_indices(self):
        constraint = {
            "tfg_distance": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": 7,
                    "entity2": 2,
                    "copy2": 1,
                    "position2": 1,
                    "atom2": "N1",
                    "min_distance": 3.0,
                    "max_distance": 5.0,
                }
            ]
        }
        feats = featurize_tfg_distances(
            self.atom_array, self.sequences, constraint
        )
        torch.testing.assert_close(
            feats["user_distance_index"], torch.tensor([[1], [2]])
        )
        torch.testing.assert_close(
            feats["user_distance_lower_bound"], torch.tensor([3.0])
        )
        torch.testing.assert_close(
            feats["user_distance_upper_bound"], torch.tensor([5.0])
        )

    def test_no_restraints_produces_canonical_empty_features(self):
        feats = featurize_tfg_distances(self.atom_array, self.sequences, {})
        self.assertEqual(tuple(feats["user_distance_index"].shape), (2, 0))
        self.assertEqual(tuple(feats["user_distance_lower_bound"].shape), (0,))
        self.assertEqual(tuple(feats["user_distance_upper_bound"].shape), (0,))

    def test_rejects_invalid_bounds(self):
        constraint = {
            "tfg_distance": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": "O1",
                    "entity2": 2,
                    "copy2": 1,
                    "position2": 1,
                    "atom2": "N1",
                    "min_distance": 6.0,
                    "max_distance": 5.0,
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "0 <= min_distance"):
            featurize_tfg_distances(self.atom_array, self.sequences, constraint)

    def test_rejects_missing_atom(self):
        constraint = {
            "tfg_distance": [
                {
                    "entity1": 1,
                    "copy1": 1,
                    "position1": 1,
                    "atom1": "DOES_NOT_EXIST",
                    "entity2": 2,
                    "copy2": 1,
                    "position2": 1,
                    "atom2": "N1",
                    "max_distance": 5.0,
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "resolved to 0 atoms"):
            featurize_tfg_distances(self.atom_array, self.sequences, constraint)


if __name__ == "__main__":
    unittest.main()
