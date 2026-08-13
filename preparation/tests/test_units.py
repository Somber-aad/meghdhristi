import unittest

from preparation.units import kelvin_to_celsius, relative_humidity_from_dewpoint


class TestUnits(unittest.TestCase):
    def test_kelvin_to_celsius(self):
        self.assertAlmostEqual(kelvin_to_celsius(273.15), 0.0, places=2)
        self.assertAlmostEqual(kelvin_to_celsius(300.0), 26.85, places=2)

    def test_relative_humidity_is_100_when_dewpoint_equals_temp(self):
        rh = relative_humidity_from_dewpoint(temp_c=25.0, dewpoint_c=25.0)
        self.assertAlmostEqual(rh, 100.0, places=1)

    def test_relative_humidity_drops_as_dewpoint_spread_widens(self):
        rh_close = relative_humidity_from_dewpoint(temp_c=30.0, dewpoint_c=28.0)
        rh_far = relative_humidity_from_dewpoint(temp_c=30.0, dewpoint_c=15.0)
        self.assertLess(rh_far, rh_close)
        self.assertLess(rh_close, 100.0)


if __name__ == "__main__":
    unittest.main()
