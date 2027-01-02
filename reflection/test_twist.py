"""Fixed versus model-specific twists of the four positional features."""
from itertools import permutations
import math
import unittest

import torch

from reflection.experiment import overlay


class TwistTest(unittest.TestCase):
    def setUp(self):
        # Query 16 has visible coordinates -1, -7/8, ..., 0, ..., 7/8, 1.
        self.values = [overlay(m, 17, "cpu")[:, 16].T.double()
                       for m in ("folded", "oriented")]
        self.grid = torch.arange(9, dtype=torch.float64) / 8

    def test_all_permutation_involutions(self):
        expected = {
            "1234": (4, 0), "2134": (4, 0), "1243": (4, 0), "2143": (4, 0),
            "1324": (0, 4), "3214": (0, 0), "1432": (0, 0), "4231": (0, -4),
            "3412": (-4, 0), "4321": (-4, 0)
        }
        found = {}
        for p in permutations(range(4)):
            if not all(p[p[i]] == i for i in range(4)):
                continue
            key = "".join(str(i+1) for i in p)
            coeffs = []
            for v in self.values:
                kernel = v[:9].flip(0) @ v[8:, list(p)].T
                coeff = kernel[-1, -1].item()
                torch.testing.assert_close(kernel, coeff * torch.outer(self.grid, self.grid))
                self.assertEqual(torch.linalg.eigvalsh(kernel).min().item() >= -1e-10, coeff >= 0)
                coeffs.append(coeff)
            found[key] = tuple(coeffs)
        self.assertEqual(found, expected)
        self.assertEqual(sum(min(pair) >= 0 for pair in found.values()), 7)

    def test_common_orthogonal_involution(self):
        u, w = self.values[1][-1] / 2, self.values[1][0] / 2
        basis = torch.stack((u, w), dim=1)
        h = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64) / math.sqrt(2)
        identity = torch.eye(4, dtype=torch.float64)
        q = identity + basis @ (h - identity[:2, :2]) @ basis.T
        torch.testing.assert_close(q @ q, identity)
        torch.testing.assert_close(q.T @ q, identity)
        for v in self.values:
            kernel = v[:9].flip(0) @ q @ v[8:].T
            torch.testing.assert_close(kernel, 2*math.sqrt(2) * torch.outer(self.grid, self.grid))


if __name__ == "__main__":
    unittest.main()
