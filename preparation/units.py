"""Standard target units for approved MVP variables, plus a couple of
well-established, source-independent conversion functions.

Source-specific conversions (e.g. IMD rainfall .GRD decoding) are
implemented once real raw data actually exists for that source — see
docs/DATA_SOURCES.md for what's pending. Nothing here guesses a source's
native unit; these are generic physics/meteorology formulas usable
regardless of which source eventually supplies the input.
"""
import math

STANDARD_UNITS = {
    "rainfall": "mm",
    "temperature": "degC",
    "humidity": "percent (relative humidity)",
    "soil_moisture": "volumetric fraction (m3/m3), 0-1",
    "elevation_dem": "m",
    "population": "count per pixel",
}


def kelvin_to_celsius(kelvin: float) -> float:
    return kelvin - 273.15


def relative_humidity_from_dewpoint(temp_c: float, dewpoint_c: float) -> float:
    """Relative humidity (%) from air temperature and dewpoint (deg C),
    via the Magnus-Tetens / August-Roche-Magnus approximation. Intended
    for ERA5-Land's 2m temperature + 2m dewpoint temperature outputs
    once that source is unblocked (see era5_land_humidity.yaml).
    """
    a, b = 17.62, 243.12

    def saturation_vapor_pressure(t):
        return 6.112 * math.exp((a * t) / (b + t))

    es = saturation_vapor_pressure(temp_c)
    e = saturation_vapor_pressure(dewpoint_c)
    return round(100 * e / es, 2)
