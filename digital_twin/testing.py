"""TEST FIXTURE UTILITIES ONLY — not used by bootstrap.py, the CLI demo,
or the API.

Generates a synthetic grid over a bounding box purely to exercise the
Digital Twin's spatial-unit architecture against more than one unit,
demonstrating it can later hold a real multi-cell grid. This is NOT real
climate data and NOT the finalized ML grid — Phase 2 explicitly left
that decision open (see docs/DECISIONS.md), and this module must never
be used to pretend otherwise. Every unit is tagged kind="test_fixture"
and unit_id prefixed "TEST_FIXTURE_".
"""
import json

from digital_twin.models import SpatialUnit


def make_synthetic_test_grid(bbox: tuple, cell_size_deg: float = 0.05, crs: str = "EPSG:4326") -> list:
    import math

    minx, miny, maxx, maxy = bbox
    n_cols = math.ceil(round((maxx - minx) / cell_size_deg, 9))
    n_rows = math.ceil(round((maxy - miny) / cell_size_deg, 9))

    cells = []
    for i in range(n_cols):
        cell_minx = minx + i * cell_size_deg
        cell_maxx = min(cell_minx + cell_size_deg, maxx)
        for j in range(n_rows):
            cell_miny = miny + j * cell_size_deg
            cell_maxy = min(cell_miny + cell_size_deg, maxy)
            geometry = {
                "type": "Polygon",
                "coordinates": [[
                    [cell_minx, cell_miny], [cell_maxx, cell_miny],
                    [cell_maxx, cell_maxy], [cell_minx, cell_maxy],
                    [cell_minx, cell_miny],
                ]],
            }
            cells.append(SpatialUnit(
                unit_id=f"TEST_FIXTURE_grid_{i}_{j}",
                kind="test_fixture",
                geometry_geojson=json.dumps(geometry),
                crs=crs,
                bbox=(cell_minx, cell_miny, cell_maxx, cell_maxy),
            ))
    return cells
