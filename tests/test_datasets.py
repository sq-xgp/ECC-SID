import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from ecc_sid.__main__ import main
from ecc_sid.datasets import catalog, check, expand, resolve_files


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_layouts(self):
        for key, size in {"beauty": 2, "ebnerd": 6, "yambda": 2, "recflow": 37}.items():
            with self.subTest(dataset=key):
                config = catalog()[key]
                inputs = resolve_files(config, self.root / key)
                for paths in inputs.values():
                    for path in paths:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b"fixture")
                self.assertEqual(check(config, self.root / key), (size, []))

    def test_daily_gap_and_empty_input(self):
        config = catalog()["recflow"]
        paths = resolve_files(config, self.root)["impressions"]
        self.assertEqual(paths[0].name, "2024-01-13.feather")
        self.assertEqual(paths[-1].name, "2024-02-18.feather")
        paths[0].parent.mkdir()
        for path in paths:
            path.write_bytes(b"fixture")
        paths[1].unlink()
        paths[3].write_bytes(b"")
        self.assertEqual(check(config, self.root), (37, [paths[1], paths[3]]))

    def test_register_by_config(self):
        item = {"name": "Example", "files": {"events": "events.csv"}}
        (self.root / "example.json").write_text(json.dumps(item))
        self.assertEqual(catalog(self.root), {"example": item})

    def test_invalid_range(self):
        with self.assertRaises(ValueError):
            expand({"pattern": "{date}", "start": "2024-02-01", "end": "2024-01-01"})

    def test_file_must_be_inside_root(self):
        for rel in ("../outside", "/absolute", ""):
            with self.assertRaises(ValueError):
                resolve_files({"files": {"events": rel}}, self.root)

    def test_cli_override(self):
        with redirect_stdout(StringIO()):
            args = ["check", "beauty", "--root", str(self.root)]
            self.assertEqual(main(args), 1)
            for name in ("reviews_Beauty_5.json.gz", "verified_meta_Beauty.json.gz"):
                (self.root / name).write_bytes(b"fixture")
            self.assertEqual(main(args), 0)
