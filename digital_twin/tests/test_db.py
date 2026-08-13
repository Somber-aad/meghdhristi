import tempfile
import unittest
from pathlib import Path

from digital_twin.db import connect


class TestDb(unittest.TestCase):
    def test_connect_creates_schema(self):
        with tempfile.TemporaryDirectory() as d:
            conn = connect(Path(d) / "test.sqlite")
            tables = {
                row[0]
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            self.assertIn("spatial_units", tables)
            self.assertIn("state_records", tables)
            conn.close()


if __name__ == "__main__":
    unittest.main()
