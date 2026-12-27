"""How the engine reads models: reserved models, tables in pieces and experts from the drive, on files made here.

The programs are built by make test from engine/tests.
"""
import os
import pathlib
import random
import subprocess
import tempfile
import unittest

import gguf

BUILD = pathlib.Path(os.environ.get("VEYRA_TEST_BUILD", pathlib.Path(__file__).resolve().parent.parent / "build" / "test"))


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=BUILD)  # /tmp may not allow reads past the file cache
        self.addCleanup(self.folder.cleanup)
        self.path = pathlib.Path(self.folder.name)

    def passes(self, name, *args, **env):
        r = subprocess.run([str(BUILD / name), *map(str, args)], env={**os.environ, **env}, capture_output=True, text=True, timeout=900)
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        return r.stdout

    def test_reserved_model(self):
        self.passes("port", gguf.write(self.path / "m.gguf", size=70 << 20), VEYRA_RESERVE="1")

    def test_table_in_one_file_and_in_pieces(self):
        row, data = 1088, random.Random(2).randbytes(1088 * 20_000)
        whole = self.path / "table"
        whole.write_bytes(data)
        self.passes("table", whole, row)
        pieces = self.path / "pieces"
        pieces.mkdir()
        size = 4 << 20
        for i in range(0, len(data), size):
            (pieces / f"part-{i // size:03d}").write_bytes(data[i:i + size])
        self.passes("table", pieces, row, whole)

    def test_experts(self):
        pack = self.path / "pack"
        pack.mkdir()
        print(self.passes("experts", pack))


if __name__ == "__main__":
    unittest.main()
