"""Model, validation, recovery and locked test inference."""

from .data import *
import torch
from torch import nn
from torch.nn import functional as F
import pandas as pd
import matplotlib.pyplot as plt


def show_table(frame):
    print(frame.to_string(index=False), flush=True)


def show_image(file, width=780):
    if "ipykernel" in sys.modules:
        from IPython.display import Image as Show, display

        display(Show(filename=str(file), width=width))
    else:
        print("Figure:", file)


def info_table(info):
    result = []
    for s in SPLITS:
        r = info["counts"][s]
        result.append(
            [
                s,
                info["source_counts"][s]["n"],
                info["selected"][s]["n"],
                r["n"],
                r["subjects"],
                r["live"],
                r["attacks"],
                r["types"][10],
            ]
        )
    return pd.DataFrame(
        result,
        columns=["Split", "Pool", "Picked", "Used", "IDs", "Live", "Attack", "3D"],
    )


def type_table(info):
    return pd.DataFrame(
        [
            [i, name] + [info["counts"][s]["types"][i] for s in SPLITS]
            for i, name in enumerate(TYPES)
        ],
        columns=["ID", "Category", *SPLITS],
    )


def preview(info, images, meta, run):
    print(
        "RQ1   What are the frozen live and pooled attack errors? How do they trade off?"
    )
    print("RQ2   How often are masks accepted compared with print and replay?")
    print("RQ3   What remains among rejected live images and accepted 3D masks?")
    print("\nSource split rule:", info["validation"])
    print(
        "One still image = one presentation. Live binary flag in source:",
        info["binary_live_flag"],
    )
    print("Internal y = 1 live, 0 attack. Source subtype 10 alone is a 3D mask.")
    show_table(info_table(info))
    show_table(type_table(info))
    print(
        "Pairwise identity overlaps: train/validation 0, train/test 0, validation/test 0."
    )
    print(
        "Cross-split duplicate crops: 0. Repeated crops within splits:",
        info["within_split_duplicates"],
    )
    print("Excluded before scoring:", info["excluded"])
    print("Box mode:", info["box_mode"], "| RGB, bilinear, 112 x 112, pixel / 255")
    print("Print 1-3 | Paper cut 4-6 | Replay 7-9 (screens) | 3D mask 10")
    print(
        "Review training crops. Stop before training if the face boxes are incorrect."
    )
    fig, axs = plt.subplots(2, 4, figsize=(9, 4.7))
    seen = set()
    chosen = []
    for j, r in enumerate(meta["train"]):
        if r[2] not in seen and r[2] in (0,1,2,4,6,7,9,10):
            chosen.append(j)
            seen.add(r[2])
        if len(chosen) == 8:
            break
    for ax in axs.flat:
        ax.axis("off")
    for ax, j in zip(axs.flat, chosen):
        ax.imshow(images["train"][j])
        ax.set_title(TYPES[meta["train"][j][2]], fontsize=10)
    fig.tight_layout()
    fig.savefig(run / "private_training.png", dpi=115)
    plt.close(fig)
    show_image(run / "private_training.png")


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Linear(64 * 14 * 14, 1)

    def forward(self, x, return_maps=False):
        a = self.features(x)
        z = self.head(self.pool(a).flatten(1)).squeeze(1)
        return (z, a) if return_maps else z


def layer_table():
    net = CNN()
    x = torch.zeros((1, 3, 112, 112))
    steps = [("RGB input", "3 x 112 x 112", 0)]
    for i, module in enumerate(
        [*net.features, net.pool, nn.Flatten(), net.head, nn.Sigmoid()]
    ):
        x = module(x)
        steps.append(
            (
                str(i + 1) + "  " + type(module).__name__,
                " x ".join(map(str, x.shape[1:])),
                sum(p.numel() for p in module.parameters()),
            )
        )
    total = sum(p.numel() for p in net.parameters() if p.requires_grad)
    check(
        total == 36129 and sum(r[2] for r in steps) == total, "Parameter count mismatch"
    )
    return pd.DataFrame(
        steps + [("Total", "", total)],
        columns=["Operation", "Output C x H x W", "Weights + biases"],
    )


def describe(config):
    show_table(layer_table())
    print(
        "Conv 3 x 3, stride 1, padding 1, 16/32/64 filters. Max pooling 2 x 2, stride 2."
    )
    print(
        "Linear head: 12,544 weights + 1 bias. Score = sigmoid(logit). Accept live when score >= threshold."
    )
    print(
        "Adam | BCEWithLogitsLoss | training only: horizontal flip p=0.5, brightness x [0.9,1.1]"
    )
    print("Minimize validation ACER per epoch on 0 to 1 in steps of 0.001.")
    print(
        "Tie rule: closest to 0.5, then higher threshold. Retain earliest best epoch."
    )
    print(json.dumps(config, indent=2))


def binary_labels(meta):
    return np.asarray([int(r[2] == 0) for r in meta], dtype=np.int64)


def curve(y, score):
    check(
        np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(),
        "Non-finite or out-of-range scores",
    )
    live = np.sort(score[y == 1].astype("float64"))
    attack = np.sort(score[y == 0].astype("float64"))
    check(len(live) and len(attack), "Both classes are required")
    ts = np.arange(1001) / 1000
    fr = np.searchsorted(live, ts, side="left")
    fa = len(attack) - np.searchsorted(attack, ts, side="left")
    return ts, fr / len(live), fa / len(attack), fr * len(attack) + fa * len(live)


def validation_point(y, score):
    ts, b, a, cost = curve(y, score)
    k = min(np.flatnonzero(cost == cost.min()), key=lambda k: (abs(k - 500), -k))
    return dict(
        tau=float(ts[k]),
        BPCER=float(b[k]),
        APCER=float(a[k]),
        ACER=float((b[k] + a[k]) / 2),
        cost=int(cost[k]),
    )


def batches(data, labels, batch, device, seed=None):
    idx = np.arange(len(labels))
    training = seed is not None
    if training:
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
    for start in range(0, len(idx), batch):
        ix = idx[start : start + batch]
        x = torch.from_numpy(data[ix]).to(device).permute(0, 3, 1, 2).float().div_(255)
        if training:
            flip = torch.from_numpy(rng.random(len(ix)) < 0.5).to(device)[
                :, None, None, None
            ]
            gain = torch.from_numpy(
                rng.uniform(0.9, 1.1, len(ix)).astype("float32")
            ).to(device)[:, None, None, None]
            x = (torch.where(flip, x.flip(3), x) * gain).clamp_(0, 1)
        yield x, torch.from_numpy(labels[ix]).to(device, dtype=torch.float32), ix


def save_torch(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def restore(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train(images, meta, cfg, run, device):
    """Only train and validation tensors are read by this function."""
    signature = digest(json.dumps(cfg, sort_keys=True).encode())
    frozen = run / "freeze.json"
    best_path = run / "best.pt"
    latest = run / "resume.pt"
    if frozen.exists():
        f = read_json(frozen)
        check(
            f["signature"] == signature and f["weights_sha256"] == file_hash(best_path),
            "Frozen settings, pack or weights changed. Restore the original run.",
        )
        print("Frozen checkpoint found. Reprinting its history without fitting again.")
        show_table(pd.DataFrame(f["history"]).round(6))
        return f
    check(
        not (run / "TEST_STARTED").exists(),
        "Test already started. Restore original frozen records.",
    )
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = CNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_func = nn.BCEWithLogitsLoss()
    ytrain = binary_labels(meta["train"])
    yv = binary_labels(meta["validation"])
    history = []
    best = None
    stale = 0
    if latest.exists():
        st = restore(latest)
        check(
            st["signature"] == signature,
            "Cache or hyperparameters differ from recovery state",
        )
        model.load_state_dict(st["net"])
        opt.load_state_dict(st["optimizer"])
        history, best, stale = st["history"], st["best"], st["stale"]
        print("Resuming from epoch", len(history))
        show_table(pd.DataFrame(history).round(6))
    print(
        "epoch  train_BCE   val_BCE   val_BPCER  val_APCER   val_ACER   tau    stale   seconds"
    )
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if stale >= cfg["patience"]:
            break
        begin = time.monotonic()
        model.train()
        total = 0.0
        for x, y, _ in batches(
            images["train"], ytrain, cfg["batch"], device, cfg["seed"] + epoch
        ):
            opt.zero_grad(set_to_none=True)
            loss = loss_func(model(x), y)
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(x)
        model.eval()
        scores = []
        vl = 0.0
        with torch.no_grad():
            for x, y, _ in batches(images["validation"], yv, cfg["batch"], device):
                logits = model(x)
                vl += loss_func(logits, y).item() * len(y)
                scores.extend(logits.sigmoid().cpu().tolist())
        p = validation_point(yv, np.asarray(scores))
        row = dict(
            epoch=epoch, train_BCE=total / len(ytrain), val_BCE=vl / len(yv), **p
        )
        check(
            math.isfinite(row["train_BCE"] + row["val_BCE"]), "Nonfinite training loss"
        )
        if best is None or p["cost"] < best["row"]["cost"]:
            best = {
                "row": dict(row),
                "net": {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                },
            }
            stale = 0
        else:
            stale += 1
        row.update(stale=stale, seconds=round(time.monotonic() - begin, 2))
        history.append(row)
        print(
            f"{epoch:4}   {row['train_BCE']:9.5f} {row['val_BCE']:9.5f} {p['BPCER']:10.5f} {p['APCER']:10.5f} {p['ACER']:10.5f} {p['tau']:7.3f} {stale:6} {row['seconds']:8.2f}",
            flush=True,
        )
        save_torch(
            latest,
            dict(
                signature=signature,
                net=model.state_dict(),
                optimizer=opt.state_dict(),
                best=best,
                history=history,
                stale=stale,
            ),
        )
    save_torch(best_path, best["net"])
    frozen_info = dict(
        signature=signature,
        config=cfg,
        weights_sha256=file_hash(best_path),
        threshold=best["row"]["tau"],
        best_epoch=best["row"]["epoch"],
        val=best["row"],
        stop_epoch=len(history),
        stop_reason="patience reached" if stale >= cfg["patience"] else "epoch limit",
        history=history,
        device=str(device),
        torch=str(torch.__version__),
    )
    atomic_json(frozen, frozen_info)
    return frozen_info


def select_indices(types, score, tau, category):
    found = np.flatnonzero(types == category)
    wrong = score < tau if category == 0 else score >= tau
    ranked = sorted(
        found.tolist(),
        key=lambda j: (not bool(wrong[j]), abs(float(score[j]) - tau), j),
    )
    return ranked[:4]


def locked_test(images, meta, freeze, run, device):
    """A single forward pass per test image. Gradient maps reuse that pass."""
    check(
        read_json(run / "freeze.json") == freeze
        and file_hash(run / "best.pt") == freeze["weights_sha256"],
        "Restore the frozen validation record",
    )
    tau = freeze["threshold"]
    cfg = freeze["config"]
    marker = run / "TEST_STARTED"
    cache = run / "private_scores.npz"
    lock = {
        "weights": freeze["weights_sha256"],
        "signature": freeze["signature"],
        "tau": tau,
    }
    y = binary_labels(meta["test"])
    types = np.array([int(r[2]) for r in meta["test"]])
    if cache.exists():
        check(marker.exists() and read_json(marker) == lock, "Different frozen model")
        with np.load(cache, allow_pickle=False) as f:
            check(
                np.array_equal(f["types"], types)
                and str(f["signature"]) == freeze["signature"],
                "Test cache mismatch",
            )
            print(
                "Reusing saved test decisions and maps. No additional test inference."
            )
            return (
                f["scores"],
                types,
                {int(i): m for i, m in zip(f["indices"], f["maps"])},
            )
    check(
        not marker.exists(),
        "A previous test was interrupted before a complete score file was saved. Inspect the log and disclose interruptions. No silent rescoring.",
    )
    model = CNN().to(device)
    model.load_state_dict(restore(run / "best.pt"))
    model.eval()
    with marker.open("x") as f:
        json.dump(lock, f)
    scores = np.empty(len(y), dtype="float64")
    heat = {}
    for x, _, idx in batches(images["test"], y, cfg["batch"], device):
        with torch.enable_grad():
            z, act = model(x, return_maps=True)
            batch_scores = z.detach().sigmoid().double()
            scores[idx] = batch_scores.cpu().numpy()
            # Use the signed score logit for the threshold decision. Samples are independent.
            target = torch.where(batch_scores >= tau, z, -z)
            grads = torch.autograd.grad(target.sum(), act)[0]
            weights = grads.mean((2, 3), keepdim=True)
            maps = (weights * act.detach()).sum(1).relu()
            maps = maps / maps.amax((1, 2), keepdim=True).clamp(min=1e-12)
            keep = np.flatnonzero(np.isin(types[idx], [0, 10]))
            for j, m in zip(idx[keep], maps[keep.tolist()].cpu().numpy()):
                heat[int(j)] = m
        if idx[-1] + 1 == len(y) or idx[-1] // 1000 != idx[0] // 1000:
            print("Scored", idx[-1] + 1, "/", len(y), flush=True)
    check(np.isfinite(scores).all(), "Nonfinite test score")
    picked = sum((select_indices(types, scores, tau, t) for t in [0, 10]), [])
    tmp = run / "pending.npz"
    np.savez_compressed(
        tmp,
        scores=scores,
        types=types,
        signature=freeze["signature"],
        indices=picked,
        maps=np.stack([heat[j] for j in picked]),
    )
    os.replace(tmp, cache)
    return scores, types, {i: heat[i] for i in picked}


def summarize(scores, types, freeze, info):
    tau = freeze["threshold"]
    accepted = scores >= tau

    def rate(mask, wrong):
        n = int(mask.sum())
        k = int((mask & wrong).sum())
        return dict(n=n, errors=k, rate=k / n if n else None)

    live = rate(types == 0, ~accepted)
    attack = rate(types != 0, accepted)
    by = {g: rate(np.isin(types, v), accepted) for g, v in GROUPS.items()}
    micro = {TYPES[t]: rate(types == t, accepted) for t in range(1, 11)}
    b = live["rate"]
    a = attack["rate"]
    m = by["3D mask"]["rate"]
    check(
        sum(x["n"] for x in by.values()) == attack["n"]
        and sum(x["errors"] for x in by.values()) == attack["errors"],
        "Attack accounting failed",
    )
    return dict(
        status=(
            "SYNTHETIC CHECK ONLY"
            if info["demo"]
            else "CelebA-Spoof | image-level evaluation"
        ),
        threshold=tau,
        BPCER=b,
        APCER=a,
        ACER=(a + b) / 2,
        APCER3D=m,
        mask_rejection=1 - m,
        live=live,
        attack=attack,
        groups=by,
        subtypes=micro,
        accuracy=float((accepted == (types == 0)).mean()),
        confusion_actual_rows_attack_live=[
            [attack["n"] - attack["errors"], attack["errors"]],
            [live["errors"], live["n"] - live["errors"]],
        ],
        print_gap_pp=100 * (m - by["Print"]["rate"]),
        replay_gap_pp=100 * (m - by["Replay"]["rate"]),
        mask_share=by["3D mask"]["n"] / attack["n"],
        parameters=36129,
        freeze=freeze,
        audit=info,
    )


def percent(x):
    return "N/A" if x is None else f"{100*x:.3f}%"


def result_table(m):
    return pd.DataFrame(
        [
            [name, v["errors"], v["n"], percent(v["rate"])]
            for name, v in [
                ("Genuine rejected", m["live"]),
                ("All attacks accepted", m["attack"]),
                *m["groups"].items(),
                *m["subtypes"].items(),
            ]
        ],
        columns=["Group or subtype", "Errors", "N", "Error rate"],
    )


def print_metrics(m):
    print("\n", m["status"], "| threshold", m["threshold"], "| unit = image")
    print("RQ1 / RQ2   Rates at the frozen threshold")
    for name in ["BPCER", "APCER", "ACER", "APCER3D", "mask_rejection", "accuracy"]:
        print(f"{name:20s} {percent(m[name])}")
    show_table(result_table(m))
    print(
        "Mask APCER minus print / replay, percentage points:",
        round(m["print_gap_pp"], 3),
        round(m["replay_gap_pp"], 3),
    )
    print(
        "Confusion matrix. Rows actual, columns predicted. Both in attack, live order."
    )
    print(np.array(m["confusion_actual_rows_attack_live"]))
