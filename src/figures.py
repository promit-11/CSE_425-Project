"""Figures for the notebook, private review and the image-free handoff."""

from .experiment import *
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap

NAVY = "#16334C"
TEAL = "#087F78"
RED = "#BD4934"
BLUE = "#306BA3"
GOLD = "#B58523"
INK = "#263C50"
PALE = "#E8EFF3"
HOT = LinearSegmentedColormap.from_list(
    "focus", ["#142741", "#246C9B", "#3EC1A9", "#FFE27D", "#E5573B"]
)


def figure_grid(n=2, height=3.4):
    fig, ax = plt.subplots(1, n, figsize=(9.6, height), squeeze=False)
    for a in ax.flat:
        a.set_axisbelow(True)
        a.grid(axis="y", color=PALE, linewidth=0.75)
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color("#B8C9D4")
        a.tick_params(labelsize=9, colors=INK)
    return fig, list(ax.flat)


def finish(fig, path, demo=True, display_now=True):
    if demo:
        fig.text(
            0.99,
            0.006,
            "GENERATED PATTERNS  /  SOFTWARE TEST ONLY",
            color=RED,
            ha="right",
            fontsize=7,
        )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=155, facecolor="white")
    plt.close(fig)
    if display_now:
        show_image(path)


def plot_training(freeze, folder, demo):
    df = pd.DataFrame(freeze["history"])
    df.to_csv(folder / "history.csv", index=False)
    fig, (a, b) = figure_grid()
    for c, l, k in [("train_BCE", "Train", BLUE), ("val_BCE", "Validation", TEAL)]:
        a.plot(df.epoch, df[c], label=l, color=k, marker=".", ms=5)
    for c, k in [("BPCER", GOLD), ("APCER", BLUE), ("ACER", TEAL)]:
        b.plot(df.epoch, df[c], label=c, color=k, marker=".", ms=5)
    for ax in (a, b):
        ax.axvline(freeze["best_epoch"], color=RED, lw=1, ls="--", label="Best epoch")
        ax.legend(fontsize=8, frameon=False)
        ax.set_xlabel("Epoch")
    a.set_title("Binary cross-entropy")
    b.set_title("Validation errors")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, folder / "training.png", demo)


def plot_test(scores, types, m, folder):
    demo = m["audit"]["demo"]
    ts, b, a, _ = curve((types == 0).astype(int), scores)
    k = round(m["threshold"] * 1000)
    check(
        abs(b[k] - m["BPCER"]) < 1e-9 and abs(a[k] - m["APCER"]) < 1e-9,
        "Operating point differs from frozen result",
    )
    pd.DataFrame(dict(threshold=ts, BPCER=b, APCER=a)).to_csv(
        folder / "descriptive_curve.csv", index=False
    )
    fig, (ax, h) = figure_grid(height=3.85)
    ax.plot(a * 100, b * 100, color=TEAL, lw=2)
    ax.scatter(
        m["APCER"] * 100,
        m["BPCER"] * 100,
        s=65,
        color=RED,
        zorder=5,
        label=f"Frozen tau = {m['threshold']:.3f}",
    )
    ax.set(
        xlim=(-3, 103),
        ylim=(-3, 103),
        xlabel="APCER (%)",
        ylabel="BPCER (%)",
        title="RQ1   /   Test error trade-off",
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    for label, mask, color in [
        ("Live", types == 0, TEAL),
        ("3D masks", types == 10, RED),
        ("Other attacks", (types > 0) & (types < 10), BLUE),
    ]:
        h.hist(
            scores[mask],
            bins=np.linspace(0, 1, 26),
            weights=np.ones(mask.sum()) * 100 / mask.sum(),
            label=label,
            histtype="step",
            lw=1.7,
            color=color,
        )
    h.axvline(m["threshold"], ls="--", lw=1.2, color=INK)
    h.set(
        xlabel="Live score",
        ylabel="Within-group share (%)",
        title="Scores by presentation type",
    )
    h.legend(frameon=False, fontsize=8)
    finish(fig, folder / "error_curve.png", demo)
    fig, (a, b) = figure_grid(height=3.6)
    cm = np.asarray(m["confusion_actual_rows_attack_live"])
    a.grid(False)
    a.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            a.text(
                j,
                i,
                f"{cm[i,j]:,}",
                ha="center",
                va="center",
                fontsize=13,
                color="white" if cm[i, j] > 0.52 * cm.max() else INK,
            )
    for setter in (a.set_xticks, a.set_yticks):
        setter([0, 1], ["Attack", "Live"])
    a.set(title="Confusion matrix", xlabel="Predicted", ylabel="Actual")
    rates = [100 * v["rate"] for v in m["groups"].values()]
    bars = b.barh(list(GROUPS), rates, color=[BLUE, BLUE, BLUE, RED], height=0.58)
    b.bar_label(bars, fmt="%.2f%%", fontsize=9, padding=3)
    b.set(
        xlim=(0, 132),
        xticks=[0, 25, 50, 75, 100],
        xlabel="APCER (%)",
        title="RQ2   /   Accepted attacks",
    )
    b.grid(False)
    b.invert_yaxis()
    finish(fig, folder / "groups.png", demo)


def describe_map(heat):
    if heat.max() <= 1e-7:
        return "No positive map", 0.0
    cells = np.array(
        [
            [x.mean() for x in np.array_split(row, 3, axis=1)]
            for row in np.array_split(heat, 3, axis=0)
        ]
    )
    i, j = np.unravel_index(cells.argmax(), cells.shape)
    return [
        "upper left",
        "upper middle",
        "upper right",
        "middle left",
        "center",
        "middle right",
        "lower left",
        "lower middle",
        "lower right",
    ][i * 3 + j], float(cells[i, j])


def evidence(scores, types, maps, images, m, run, folder):
    tau = m["threshold"]
    examples = []
    for name, t in [("live", 0), ("mask", 10)]:
        fig, axs = plt.subplots(2, 4, figsize=(9.8, 5.1))
        rawfig, raxs = plt.subplots(1, 4, figsize=(9.8, 2.95))
        for col, j in enumerate(select_indices(types, scores, tau, t)):
            rgb = images["test"][j]
            heat = maps[j]
            wrong = bool((scores[j] >= tau) != (t == 0))
            zone, strength = describe_map(heat)
            code = ("L" if t == 0 else "M") + str(col + 1)
            label = "Rejected live" if t == 0 else "Accepted mask"
            if not wrong:
                label = "Nearest correct"
            item = dict(
                code=code,
                category=name,
                status=label,
                error=wrong,
                score=float(scores[j]),
                decision="live" if scores[j] >= tau else "attack",
                zone=zone,
                mean_activation=strength,
                brightness=float(rgb.mean() / 255),
                contrast=float(rgb.astype(float).mean(axis=2).std() / 255),
            )
            examples.append(item)
            axs[0, col].imshow(rgb)
            axs[0, col].set_title(
                f"{code}  {label}\ns = {scores[j]:.4f}",
                fontsize=9,
                color=RED if wrong else TEAL,
            )
            axs[1, col].imshow(rgb)
            if strength > 0:
                axs[1, col].imshow(
                    heat,
                    cmap=HOT,
                    alpha=0.49,
                    extent=(-0.5, 111.5, 111.5, -0.5),
                    interpolation="bilinear",
                    vmin=0,
                    vmax=1,
                )
            axs[1, col].set_title(zone, fontsize=9, color=INK)
            raxs[col].imshow(heat, cmap=HOT, vmin=0, vmax=1, interpolation="bilinear")
            raxs[col].set_title(
                f"{code}  {label}\ns = {scores[j]:.4f}  /  {zone}",
                fontsize=8,
                color=INK,
            )
            for ax in (axs[0, col], axs[1, col], raxs[col]):
                ax.axis("off")
        finish(fig, run / f"private_{name}.png", m["audit"]["demo"])
        finish(rawfig, folder / f"heat_{name}.png", m["audit"]["demo"], False)
    return examples


def reading(m, examples):
    fr = m["live"]["errors"]
    fa = m["groups"]["3D mask"]["errors"]
    comparison = (
        "higher than"
        if m["BPCER"] > m["APCER3D"]
        else "lower than" if m["BPCER"] < m["APCER3D"] else "equal to"
    )
    lines = [
        f"RQ3. False rejections = {fr}. Accepted masks = {fa}. The live rejection rate was {comparison} the mask acceptance rate. The rates use different denominators and do not measure the consequences of each error."
    ]
    for name, title in [("live", "Rejected live"), ("mask", "Accepted mask")]:
        errors = [r for r in examples if r["category"] == name and r["error"]]
        if not errors:
            lines.append(
                f"{title} panel. No errors occurred. All four displayed cases are the closest correct decisions."
            )
            continue
        zones = Counter(r["zone"] for r in errors)
        zones_text = ", ".join(f"{zone} ({n})" for zone, n in zones.most_common())
        lines.append(
            f"{title} panel. Errors = {len(errors)}. Nearest correct = {4-len(errors)}. Strongest map regions among errors: {zones_text}."
        )
    return lines
