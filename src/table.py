"""Reproduce the frozen table without the model or corpus. Python standard library only."""

import json, sys
from pathlib import Path


def reprint(path):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    print(data["status"])
    if data["status"] == "pending":
        print("Extract the measured handoff ZIP into the repository first.")
        return

    def pct(x):
        return "N/A" if x is None else f"{100*x:.3f}%"

    print("Threshold", data["threshold"])
    for k in ["BPCER", "APCER", "ACER", "APCER3D", "mask_rejection", "accuracy"]:
        print(f"{k:<22} {pct(data[k])}")
    for name, row in [
        ("Live", data["live"]),
        ("All attacks", data["attack"]),
        *data["groups"].items(),
        *data["subtypes"].items(),
    ]:
        print(f"{name:<22} {row['errors']:>6}/{row['n']:<6}  {pct(row['rate'])}")


if __name__ == "__main__":
    reprint(sys.argv[1] if len(sys.argv) > 1 else "results/metrics.json")
