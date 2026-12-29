"""Optional CLI companion. Uses the same cells as the notebook."""

from .publish import *
import argparse

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pack", type=Path)
    p.add_argument("--run", type=Path, default=Path("private/run01"))
    p.add_argument("--private-pdf", action="store_true")
    p.add_argument(
        "--evaluate",
        action="store_true",
        help="Perform the locked test, then produce the report",
    )
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    out = a.run / "handoff"
    out.mkdir(exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as td:
        info, meta, images = load_pack(a.pack, td, False)
        cfg = dict(
            seed=info["seed"],
            epochs=30,
            patience=10,
            lr=0.001,
            batch=64,
            pack=file_hash(a.pack),
            pipeline=VERSION,
        )
        preview(info, images, meta, a.run)
        describe(cfg)
        f = train(images, meta, cfg, a.run, dev)
        plot_training(f, out, False)
        if a.evaluate:
            s, t, h = locked_test(images, meta, f, a.run, dev)
            m = summarize(s, t, f, info)
            print_metrics(m)
            plot_test(s, t, m, out)
            ex = evidence(s, t, h, images, m, a.run, out)
            publish(m, ex, a.run, out, a.private_pdf)
        del images
