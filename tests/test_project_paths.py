import tempfile
import unittest
from pathlib import Path

from src.utils import ensure_project_structure


class ProjectPathTests(unittest.TestCase):
    def test_ensure_project_structure_creates_processed_data_folders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            base_dir = Path(tmp_dir)

            ensure_project_structure(base_dir)

            self.assertTrue((base_dir / "data" / "processed").exists())


if __name__ == "__main__":
    unittest.main()
