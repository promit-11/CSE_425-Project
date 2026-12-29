"""Check that new run summaries stay separate from the published paper."""

import ast
import contextlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

from src.publish import publish

ROOT = Path(__file__).resolve().parents[1]


class Reports(unittest.TestCase):
    def test_export_from_saved_results(self):
        # Rebuild the summary in isolation without opening a subject image.
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "handoff"
            shutil.copytree(ROOT / "results", folder)
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            with contextlib.redirect_stdout(io.StringIO()):
                archive = publish(
                    metrics, metrics["examples"], run, folder, private=False, echo=False
                )
            with zipfile.ZipFile(archive) as files:
                self.assertIsNone(files.testzip())
                self.assertEqual(
                    {n for n in files.namelist() if n.endswith(".pdf")},
                    {"report/run_summary.pdf"},
                )
                self.assertTrue(files.read("report/run_summary.pdf").startswith(b"%PDF-"))
                self.assertEqual(json.loads(files.read("results/metrics.json")), metrics)
                for name in files.namelist():
                    self.assertNotIn("private", name.lower())
                    self.assertFalse(name.endswith((".npz", ".pt", ".rgb")))

    def test_local_and_colab_report_code_match(self):
        notebook = ROOT / "notebooks" / "CSE425_CelebA_Pack.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        notebook_code = "\n".join(
            "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
        )

        def report_functions(source):
            return {
                node.name: ast.dump(node)
                for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name in {"publish", "build_pdf"}
            }

        local_code = "\n".join(
            (ROOT / "src" / filename).read_text(encoding="utf-8")
            for filename in ("paper.py", "publish.py")
        )
        local = report_functions(local_code)
        self.assertEqual(set(local), {"publish", "build_pdf"})
        self.assertEqual(local, report_functions(notebook_code))
