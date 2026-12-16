import unittest
import numpy as np

from scripts.decompose_cell_animal_variance import components


class DecompositionTests(unittest.TestCase):
    def test_unequal_animals_and_singleton(self):
        x = np.array([[0, 1], [2, 1], [4, 4]])
        part = components(x, ["a", "a", "b"])
        self.assertEqual(part["singletons"], 1)
        self.assertAlmostEqual(part["within_animal"], 2/3)
        self.assertAlmostEqual(part["between_animals"], 4.)
        self.assertAlmostEqual(part["total"], 14/3)
        self.assertEqual(components(x[::-1]+9, ["b", "a", "a"]), part)

    def test_one_animal(self):
        part = components([[0], [2]], [1, 1])
        self.assertEqual(part["within_animal"], 1.)
        self.assertEqual(part["between_animals"], 0.)

    def test_all_singletons(self):
        part = components([[0], [2]], [1, 2])
        self.assertEqual(part["within_animal"], 0.)
        self.assertEqual(part["between_animals"], 1.)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            components([[np.nan]], [1])
        with self.assertRaises(ValueError):
            components([[1], [2]], [1])


if __name__ == "__main__":
    unittest.main()
