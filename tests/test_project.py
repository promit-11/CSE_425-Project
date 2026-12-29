import unittest
from src.publish import *


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_both_split_variants(self):
        src = self.root / "CelebA_Spoof"
        fixture(src)
        with zipfile.ZipFile(self.root / "raw.zip", "w") as z:
            for p in src.rglob("*"):
                if p.is_file():
                    z.write(p, p.relative_to(self.root))
        out = self.root / "compact.zip"
        pack_data(self.root / "raw.zip", out, (0, 0, 0), demo=True)
        info, met, im = load_pack(out, self.root / "cache", True)
        self.assertEqual(im["test"].shape, (84, 112, 112, 3))
        self.assertEqual(info["counts"]["test"]["types"][10], 6)
        with self.assertRaises(ValueError):
            load_pack(out, self.root / "cache2", False)
        (src / "metas/intra_test/val_label.json").unlink()
        groups, info = choose_records(Release(src), [0, 0, 0], 425)
        self.assertIn("1/9", info["validation"])
        self.assertTrue(
            set(j[0] for j in groups["train"]).isdisjoint(
                j[0] for j in groups["validation"]
            )
        )

    def test_leakage(self):
        groups = {s: [("01", "img", 0), ("1", "fake", 1)] for s in SPLITS}
        with self.assertRaisesRegex(ValueError, "leakage"):
            audit(groups)
        self.assertEqual(
            subject_and_path("Data/train/0001/live/x.png")[0],
            subject_and_path("Data/test/1/spoof/y.jpg")[0],
        )

    def test_malformed(self):
        with self.assertRaises(ValueError):
            subject_and_path("../../file")
        with self.assertRaises(ValueError):
            curve(np.array([0, 1]), np.array([0.8, np.nan]))

    def test_network(self):
        net = CNN()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 36129)
        self.assertEqual(net(torch.zeros(3, 3, 112, 112)).shape, (3,))

    def test_grid(self):
        y = np.array([1, 1, 0, 0])
        s = np.array([0.5, 0.3, 0.2, 0.5])
        p = validation_point(y, s)
        self.assertEqual(p["ACER"], 0.25)
        self.assertEqual(p["tau"], 0.3)
        self.assertEqual(validation_point(y, np.ones(4) * 0.5)["tau"], 0.5)

    def test_counts(self):
        t = np.array([0, 0, 1, 2, 4, 7, 10, 10])
        s = np.array([0.5, 0.4, 0.5, 0.2, 0.1, 0.3, 0.9, 0.1])
        m = summarize(s, t, {"threshold": 0.5}, {"demo": True})
        self.assertEqual(m["live"]["errors"], 1)
        self.assertEqual(m["attack"]["errors"], 2)
        self.assertAlmostEqual(m["ACER"], (1 / 3 + 0.5) / 2)
        self.assertEqual(m["APCER3D"], 0.5)
        self.assertIsNone(m["subtypes"]["Phone"]["rate"])

    def test_fallback(self):
        a = np.array([0.51, 0.7, 0.96, 0.62, 0.8])
        self.assertEqual(select_indices(np.zeros(5), a, 0.5, 0), [0, 3, 1, 4])

    def test_checkpoint(self):
        rng = np.random.default_rng(425)
        x = {s: rng.integers(0, 255, (8, 112, 112, 3), dtype=np.uint8) for s in SPLITS}
        meta = {s: [(s, "", t) for t in [0] * 4 + [10] * 4] for s in SPLITS}
        cfg = dict(epochs=1, batch=4, seed=425, patience=10, lr=0.001, pack="test")
        dev = torch.device("cpu")
        f = train(x, meta, cfg, self.root, dev)
        (self.root / "freeze.json").unlink()
        f = train(x, meta, cfg, self.root, dev)
        self.assertEqual(f["stop_epoch"], 1)
        s, t, maps = locked_test(x, meta, f, self.root, dev)
        second, _, _ = locked_test({}, meta, f, self.root, dev)
        self.assertTrue(np.array_equal(second, s))
        self.assertEqual(len(maps), 8)
        with self.assertRaises(ValueError):
            locked_test(x, meta, dict(f, threshold=0.23), self.root, dev)
        with self.assertRaises(ValueError):
            train(x, meta, dict(cfg, batch=8), self.root, dev)
