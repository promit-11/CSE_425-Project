"""Check the recorded evidence without importing PyTorch or reading any faces."""
import csv
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
M = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))


def read_csv(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Evidence(unittest.TestCase):
    def test_counts(self):
        splits = read_csv("splits.csv")
        self.assertEqual(sum(int(s["Used"]) for s in splits), 20499)
        for s in splits:
            c = M["audit"]["counts"][s["Split"]]
            self.assertEqual(c["n"], c["live"] + c["attacks"])
            self.assertEqual(c["n"], int(s["Used"]))
            self.assertEqual(c["types"], [int(t[s["Split"]]) for t in read_csv("counts.csv")])
        self.assertEqual(M["audit"]["cross_split_dedup"]["removed"], 1)

    def test_frozen_epoch(self):
        f = M["freeze"]
        history = read_csv("history.csv")
        self.assertEqual(len(history), f["stop_epoch"])
        for row in history:
            self.assertAlmostEqual(float(row["ACER"]), (float(row["BPCER"]) + float(row["APCER"])) / 2)
        best = min(history, key=lambda row: float(row["ACER"]))
        self.assertEqual(int(best["epoch"]), f["best_epoch"])
        self.assertEqual(float(best["tau"]), M["threshold"])
        self.assertEqual(M["threshold"], f["threshold"])

    def test_metrics(self):
        (tn, fp), (fn, tp) = M["confusion_actual_rows_attack_live"]
        self.assertEqual([tn, fp, fn, tp], [2970, 1243, 195, 1592])
        self.assertAlmostEqual(M["BPCER"], fn / (fn + tp))
        self.assertAlmostEqual(M["APCER"], fp / (fp + tn))
        self.assertAlmostEqual(M["ACER"], (M["APCER"] + M["BPCER"]) / 2)
        self.assertAlmostEqual(M["accuracy"], (tn + tp) / (tn + fp + fn + tp))
        for key in ("groups", "subtypes"):
            rows = M[key].values()
            self.assertEqual(sum(r["n"] for r in rows), tn + fp)
            self.assertEqual(sum(r["errors"] for r in rows), fp)
            for r in rows:
                self.assertAlmostEqual(r["rate"], r["errors"] / r["n"])
        self.assertEqual(M["groups"]["3D mask"], M["subtypes"]["3D mask"])
        self.assertAlmostEqual(M["APCER3D"], 51 / 306)
        self.assertAlmostEqual(M["mask_rejection"], 255 / 306)

    def test_curve(self):
        rows = read_csv("descriptive_curve.csv")
        self.assertEqual(len(rows), 1001)
        for i, r in enumerate(rows):
            self.assertEqual(float(r["threshold"]), i / 1000)
            if i:
                self.assertGreaterEqual(float(r["BPCER"]), float(rows[i-1]["BPCER"]))
                self.assertLessEqual(float(r["APCER"]), float(rows[i-1]["APCER"]))
        for field in ("APCER", "BPCER"):
            self.assertAlmostEqual(float(rows[round(M["threshold"]*1000)][field]), M[field])

    def test_examples(self):
        examples = read_csv("example_notes.csv")
        self.assertEqual([r["code"] for r in examples], [f"{letter}{i}" for letter in "LM" for i in range(1,5)])
        for r in examples:
            self.assertEqual(r["error"], "True")
            self.assertEqual(float(r["score"]) >= M["threshold"], r["category"] == "mask")

    def test_notebook_is_clean(self):
        notebook = json.loads((ROOT / "notebooks/CSE425_CelebA_Pack.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            self.assertFalse(cell.get("attachments"))
            self.assertFalse(cell.get("outputs"))
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), "notebook", "exec")
