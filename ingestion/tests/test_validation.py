import json
import tempfile
import unittest
from pathlib import Path

from ingestion.exceptions import ValidationError
from ingestion.validation import validate_geojson, validate_tiff_signature


class TestValidation(unittest.TestCase):
    def test_valid_geojson_passes(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sample.geojson"
            path.write_text(json.dumps({
                "type": "FeatureCollection",
                "features": [{"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": []}}],
            }))
            data = validate_geojson(path)
            self.assertEqual(data["type"], "FeatureCollection")

    def test_empty_feature_collection_fails(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "empty.geojson"
            path.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
            with self.assertRaises(ValidationError):
                validate_geojson(path)

    def test_missing_file_fails(self):
        with self.assertRaises(ValidationError):
            validate_geojson(Path("does_not_exist.geojson"))

    def test_valid_tiff_signature_passes(self):
        validate_tiff_signature(b"II*\x00restofheader")
        validate_tiff_signature(b"II+\x00restofheader")

    def test_invalid_tiff_signature_fails(self):
        with self.assertRaises(ValidationError):
            validate_tiff_signature(b"<html><body>not a tiff")


if __name__ == "__main__":
    unittest.main()
