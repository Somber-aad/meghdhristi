import unittest

from digital_twin.testing import make_synthetic_test_grid


class TestSyntheticGrid(unittest.TestCase):
    def test_grid_covers_bbox_and_is_clearly_labeled(self):
        cells = make_synthetic_test_grid((72.80, 18.90, 72.90, 19.00), cell_size_deg=0.05)
        self.assertEqual(len(cells), 4)  # 2x2 grid
        for cell in cells:
            self.assertTrue(cell.unit_id.startswith("TEST_FIXTURE_"))
            self.assertEqual(cell.kind, "test_fixture")


if __name__ == "__main__":
    unittest.main()
