"""Regression coverage for V3 on generated patterns only."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from src.data import fixture, pack_data, load_pack


class Pack(unittest.TestCase):
    def test_test_membership_wins(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            fixture(root)
            target = root / "sample.pack.zip"
            for split in ["train/0000", "val/0100"]:
                shutil.copyfile(root / "Data/test/0200/live/000.png",
                                root / "Data" / split / "live/000.png")
            info = pack_data(root, target, demo=True)
            self.assertEqual(info["cross_split_dedup"]["removed"], 2)
            self.assertEqual(info["counts"]["test"]["n"], 84)
            other, meta, images = load_pack(target, root/"cache", True)
            self.assertEqual(other["counts"], info["counts"])
            self.assertEqual(len(meta["train"]), 167)
            self.assertEqual(len(meta["validation"]), 55)
            del images
