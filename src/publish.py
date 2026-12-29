"""Save only aggregate evidence and no face pixels in the upload bundle."""

from .paper import *


def publish(m, examples, run, folder, private, echo=True):
    m["examples"] = examples
    for line in reading(m, examples):
        print(line)
    show_table(pd.DataFrame(examples).round(5))
    atomic_json(folder / "metrics.json", m)
    pd.DataFrame(examples).to_csv(folder / "example_notes.csv", index=False)
    result_table(m).to_csv(folder / "errors.csv", index=False)
    type_table(m["audit"]).to_csv(folder / "counts.csv", index=False)
    info_table(m["audit"]).to_csv(folder / "splits.csv", index=False)
    layer_table().to_csv(folder / "layers.csv", index=False)
    build_pdf(folder / "run_summary.pdf", m, examples, run, folder, echo=echo)
    if private:
        build_pdf(
            run / "PRIVATE_with_faces.pdf", m, examples, run, folder, private=True
        )
        print(
            "Private illustrated report (keep internal):",
            run / "PRIVATE_with_faces.pdf",
        )
    output = run / ("PRACTICE_ONLY.zip" if m["audit"]["demo"] else "CSE425_Handoff.zip")
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in [
            "run_summary.pdf",
            "metrics.json",
            "training.png",
            "history.csv",
            "error_curve.png",
            "groups.png",
            "heat_live.png",
            "heat_mask.png",
            "counts.csv",
            "splits.csv",
            "errors.csv",
            "example_notes.csv",
            "layers.csv",
            "descriptive_curve.csv",
        ]:
            z.write(
                folder / name,
                ("report/" if name.endswith("pdf") else "results/") + name,
            )
    print("Report:", folder / "run_summary.pdf")
    print("Handoff (no face crops, source paths, IDs or weights):", output)
    print("Private frozen weights:", run / "best.pt")
    return output
