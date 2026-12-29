"""Measured run report. All printed rates come from the same metrics object."""

from .figures import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import simpleSplit

refs = [
    "ISO/IEC 30107-3:2017. Information technology. Biometric presentation attack detection. Part 3. Testing and reporting. ISO, 2017.",
    "I. Chingovska, A. Anjos and S. Marcel. On the effectiveness of local binary patterns in face anti-spoofing. BIOSIG, 2012.",
    "Z. Zhang et al. A face antispoofing database with diverse attacks. ICB, 2012.",
    "N. Erdogmus and S. Marcel. Spoofing face recognition with 3D masks. IEEE Transactions on Information Forensics and Security, 9(7), 1084-1097, 2014.",
    "A. George et al. Biometric face presentation attack detection with multi-channel convolutional neural network. IEEE TIFS 15, 42-55, online 2019.",
    "Y. Atoum et al. Face anti-spoofing using patch and depth-based CNNs. IJCB, 2017.",
    "Y. Liu, A. Jourabloo and X. Liu. Learning deep models for face anti-spoofing: Binary or auxiliary supervision. CVPR, 2018.",
    "Y. Zhang et al. CelebA-Spoof: Large-scale face anti-spoofing dataset with rich annotations. ECCV, 2020. arXiv:2007.12342. See Fig. 3 and the project annotation guide.",
    "S. Jia, G. Guo and Z. Xu. A survey on 3D mask presentation attack detection and countermeasures. Pattern Recognition 98, 2020. doi:10.1016/j.patcog.2019.107032.",
    "S. Chen et al. A dual-stream framework for 3D mask face presentation attack detection. ICCV Workshops, 2021.",
    "R. R. Selvaraju et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 2017. doi:10.1109/ICCV.2017.74.",
    "S. Q. Liu, X. Lan and P. C. Yuen. Remote photoplethysmography correspondence feature for 3D mask face presentation attack detection. ECCV, 2018.",
]


class Paper:
    def __init__(self, file, demo, private, echo):
        self.c = Canvas(str(file), pagesize=A4)
        self.c.setTitle("CSE425 | Face liveness with 3D-mask rejection")
        self.w, self.h = A4
        self.n = 0
        self.echo = echo
        self.tag = (
            "SYNTHETIC CHECK   /   NO RESEARCH RESULTS"
            if demo
            else (
                "PRIVATE   /   CONTAINS FACE CROPS"
                if private
                else "RUN REPORT   /   NO FACE CROPS"
            )
        )

    def txt(self, x, y, t, size=10, font="Helvetica", color=INK):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, y, str(t))

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, y, w, h, fill=1, stroke=0)

    def page(self, section, title):
        if self.n:
            self.c.showPage()
        self.n += 1
        self.rect(0, self.h - 7, self.w, 7, TEAL)
        self.txt(
            43,
            795,
            "CSE425   /   EEE474       NEURAL NETWORKS",
            9,
            "Helvetica-Bold",
            NAVY,
        )
        self.txt(
            326,
            795,
            self.tag,
            8,
            "Helvetica-Bold",
            RED if "SYNTHETIC" in self.tag else TEAL,
        )
        self.txt(43, 752, section.upper(), 10, "Helvetica-Bold", TEAL)
        self.txt(43, 717, title, 24, "Helvetica-Bold", NAVY)
        self.rect(43, 48, 509, 1, PALE)
        self.txt(
            43,
            28,
            "BRAC University    /    RGB presentation attack detection",
            9,
            "Helvetica",
            NAVY,
        )
        self.txt(530, 28, f"{self.n:02}", 10, "Helvetica-Bold", TEAL)
        self.y = 688
        if self.echo:
            print("\n" + section.upper() + "  |  " + title)

    def guard(self):
        if self.y < 47:
            raise ValueError(f"Page {self.n} overflow. Adjust report content.")

    def paragraph(self, t, size=11):
        if self.echo:
            print(t)
        for line in simpleSplit(t, "Helvetica", size, 507):
            self.txt(43, self.y, line, size)
            self.y -= size * 1.42
        self.y -= 9
        self.guard()

    def sub(self, t):
        if self.echo:
            print("\n" + t)
        self.y -= 5
        self.txt(43, self.y, t, 13, "Helvetica-Bold", TEAL)
        self.y -= 21

    def table(self, frame, widths, h=21, size=9):
        check(sum(widths) <= 510, "Table too wide")
        for i, row in enumerate([list(frame.columns)] + frame.values.tolist()):
            self.rect(
                43,
                self.y - h + 5,
                sum(widths),
                h,
                NAVY if i == 0 else "#EFF5F6" if i % 2 else "#FAFBFC",
            )
            x = 43
            for val, w in zip(row, widths):
                t = str(val)
                font = "Helvetica-Bold" if not i else "Helvetica"
                scale = min(size, (w - 10) / max(1, stringWidth(t, font, 1)))
                check(scale >= 7, "Cell too long: " + t)
                self.txt(
                    x + 5,
                    self.y - h + 5 + (h - scale) / 2 + 1.6,
                    t,
                    scale,
                    font,
                    "#FFFFFF" if not i else INK,
                )
                x += w
            self.y -= h
        self.y -= 12
        self.guard()

    def fig(self, file, maxh=190):
        with Image.open(file) as im:
            w, h = im.size
        scale = min(509 / w, maxh / h)
        w *= scale
        h *= scale
        self.y -= h
        self.c.drawImage(str(file), (self.w - w) / 2, self.y, width=w, height=h)
        self.y -= 14
        self.guard()

    def save(self):
        self.c.save()


def build_pdf(file, m, ex, run, folder, private=False, echo=False):
    info = m["audit"]
    f = m["freeze"]
    cfg = f["config"]
    tau = f["threshold"]
    p = Paper(file, info["demo"], private, echo)
    p.page("Study overview", "Face liveness with 3D-mask rejection")
    p.sub("Abstract")
    if info["demo"]:
        p.paragraph(
            "Software check only. Every number and image on these pages comes from generated stripe patterns. No result in this file estimates biometric performance."
        )
    else:
        p.paragraph(
            "This run evaluates an RGB presentation attack detector on CelebA-Spoof [8]. The unit of analysis is one labeled still image. A three-block convolutional neural network assigns a live score. Validation fixes the model and decision threshold before the held-out images are scored."
        )
    p.paragraph(
        f"At the frozen threshold of {tau:.3f}, the test set of {info['counts']['test']['n']:,} images produced BPCER {percent(m['BPCER'])}, pooled APCER {percent(m['APCER'])}, ACER {percent(m['ACER'])} and 3D-mask APCER {percent(m['APCER3D'])}. The model rejected {percent(m['mask_rejection'])} of labeled 3D masks."
    )
    p.sub("Introduction")
    p.paragraph(
        "A face recognizer estimates identity. A liveness detector decides whether to accept a presentation as genuine. A three-dimensional mask can preserve facial geometry that distinguishes a person from a flat photograph. This study tests whether a small RGB model can separate these cases without a depth sensor."
    )
    p.sub("Research questions")
    p.paragraph(
        "RQ1. How often are genuine images rejected and attacks accepted at the validation threshold? How do both rates move across the threshold sweep?"
    )
    p.paragraph(
        "RQ2. How does acceptance of 3D masks compare with print and replay attacks under the same decision rule?"
    )
    p.paragraph(
        "RQ3. Which false rejections and mask acceptances remain? Which image regions receive the strongest positive activation in those cases?"
    )
    p.sub("Why CelebA-Spoof?")
    p.paragraph(
        "The corpus provides live faces, prints, cutouts, screen replays and 3D masks in one collection [8]. Supplied face boxes and subject IDs support the same RGB preprocessing and identity separation across attack families. One threshold applies to all four families."
    )
    p.page("Background", "Related work")
    p.sub("Two kinds of failure")
    p.paragraph(
        "The biometric testing framework [1] distinguishes errors on bona fide presentations from errors on attacks. The course uses a pooled attack error and averages it with the genuine rejection rate. Pooling weights each attack family by its prevalence in the sample. A result dominated by one type of attack can conceal poor performance on another."
    )
    p.paragraph(
        "Replay-Attack [2] and CASIA-FASD [3] examine photographs and screen presentations. A model may exploit printing artifacts, display patterns or image boundaries. Those features can change with the recording device and need not be present on a shaped mask."
    )
    p.sub("Why isolate the mask class?")
    p.paragraph(
        "3DMAD [4] motivates testing shaped attacks separately. The survey by Jia et al. [9] describes the variety of masks and sensing strategies, and WMCA [5] provides several imaging channels. Liu et al. [12] investigate temporal physiological information. A single RGB crop cannot recover a pulse sequence, so those results provide context rather than a directly comparable baseline."
    )
    p.sub("The model choice")
    p.paragraph(
        "Atoum et al. [6] combine patch and depth information. Liu et al. [7] study auxiliary supervision. Chen et al. [10] investigate two complementary convolution streams for 3D-mask detection. The present design uses only a binary loss, so mask subtype never becomes a training target. Grad-CAM [11] supports a limited inspection of the resulting spatial evidence."
    )
    p.sub("Study gap")
    p.paragraph(
        "CelebA-Spoof [8] supplies detailed attack annotations. A single frozen threshold makes it possible to compare mask acceptance with the pooled attack rate and two other attack families without optimizing a separate operating point for each group."
    )
    p.page("Data   /   RQ1 and RQ2", "Identity and sample audit")
    p.paragraph(
        info["validation"]
        + " Pool is the number of input labels per split after any validation holdout. Picked counts precede crop checks. Used counts are the actual analysis denominators."
    )
    p.table(info_table(info), [92, 63, 58, 61, 52, 57, 66, 59])
    p.paragraph(
        f"Selection seed {info['seed']}. Caps in train, validation, test order: {info['limits']} (0 uses all available). A capped run is a sampled protocol. Sampling is uniform without replacement within each split, independent of the subtype."
    )
    p.sub("Image counts by subtype")
    p.table(type_table(info), [47, 168, 99, 104, 90], h=18)
    p.paragraph(
        "Pairwise subject-ID intersections are empty. The audit also rejects identical 112-pixel crops in different splits. It assumes folder identities are correct. Visually similar files can have different pixel hashes."
    )
    p.paragraph(
        "Excluded by split: "
        + " | ".join(s + " " + str(info["excluded"][s] or "none") for s in SPLITS)
        + f". Repeated crops within splits: {info['within_split_duplicates']}.",
        10,
    )
    p.paragraph(
        "Labels follow Fig. 3 of [8]. Types 1-3 are print, 4-6 paper cut, 7-9 replay on screens and 10 alone is a 3D mask. Replay refers to the source category. This image study does not measure motion.",
        10,
    )
    p.page("Method   /   Algorithm 1", "From an RGB crop to a live score")
    box = {
        "xywh224": "Box values give left, top, width and height on a 224 by 224 reference grid, scaled to each image and clipped to its bounds.",
        "native_xywh": "Boxes use left, top, width and height in native pixels, clipped to image bounds.",
        "precropped": "The input consists of previously cropped face images.",
    }[info["box_mode"]]
    p.paragraph(
        box
        + " Bilinear resizing produces 112 by 112 RGB crops. Pixel intensities are divided by 255. Training alone uses horizontal flips with probability 0.5 and brightness factors sampled uniformly from 0.9 to 1.1."
    )
    p.table(layer_table(), [177, 180, 151], h=19)
    p.paragraph(
        "Each convolution uses a 3 by 3 kernel, stride 1, padding 1 and a learned bias per output channel. Pooling halves height and width with a 2 by 2 window and stride 2. The final layer contains 12,544 weights and one bias."
    )
    p.paragraph(
        "For flattened features h, the model produces z = w^T h + b. The live score is s = 1 / (1 + exp(-z)). The decision is live if s >= tau. A score close to one supports a live decision. Probability calibration was not tested."
    )
    p.page("Method   /   Algorithm 2", "Model and threshold selection")
    p.paragraph(
        f"The target is 1 for genuine images and 0 for every attack. Adam optimizes mean binary cross-entropy on logits with learning rate {cfg['lr']}, batch size {cfg['batch']} and seed {cfg['seed']}. The maximum is {cfg['epochs']} epochs. Patience is {cfg['patience']} epochs without a strict validation ACER improvement."
    )
    p.paragraph(
        "For each epoch the validation sweep examines thresholds 0.000 to 1.000 in steps of 0.001. Ties favor the value closest to 0.5, then the higher threshold. The first best epoch is retained. Labels never set a separate threshold for an attack type."
    )
    p.fig(folder / "training.png", 180)
    p.table(
        pd.DataFrame(
            [
                ["Selected epoch", f["best_epoch"]],
                ["Stopped epoch", str(f["stop_epoch"]) + " (" + f["stop_reason"] + ")"],
                ["Validation BPCER", percent(f["val"]["BPCER"])],
                ["Validation APCER", percent(f["val"]["APCER"])],
                ["Validation ACER", percent(f["val"]["ACER"])],
                ["Frozen threshold", f"{tau:.3f}"],
            ],
            columns=["Validation record", "Value"],
        ),
        [253, 255],
    )
    p.paragraph(
        f"PyTorch {f['torch']}, device {f['device']}. The saved weights have SHA-256 prefix {f['weights_sha256'][:16]}. The configuration and data-pack hashes accompany the metrics.",
        10,
    )
    p.page("Results   /   RQ1 and Algorithm 3", "Errors at the frozen threshold")
    p.paragraph(
        "The locked evaluation scores each test image in one forward pass for this run. The curve and the table reuse the same saved predictions. The sweep below describes the trade-off. It does not select a new threshold."
    )
    p.table(
        pd.DataFrame(
            [
                [
                    "BPCER",
                    "False rejects / live",
                    str(m["live"]["errors"]) + " / " + str(m["live"]["n"]),
                    percent(m["BPCER"]),
                ],
                [
                    "APCER",
                    "False accepts / attacks",
                    str(m["attack"]["errors"]) + " / " + str(m["attack"]["n"]),
                    percent(m["APCER"]),
                ],
                ["ACER", "(BPCER + APCER) / 2", "-", percent(m["ACER"])],
                ["Accuracy", "All correct / all images", "-", percent(m["accuracy"])],
            ],
            columns=["Metric", "Definition", "Counts", "Rate"],
        ),
        [100, 207, 111, 89],
    )
    p.fig(folder / "error_curve.png", 206)
    p.paragraph(
        f"At tau = {tau:.3f}, raising the threshold can only maintain or reduce attack acceptance and maintain or increase live rejection. The histogram compares within-group score shares. A concentration near the threshold indicates decisions sensitive to small changes."
    )
    p.sub("Confusion matrix in image counts")
    p.table(
        pd.DataFrame(
            [
                [t, *v]
                for t, v in zip(
                    ["Attack", "Live"], m["confusion_actual_rows_attack_live"]
                )
            ],
            columns=["Actual", "Predicted attack", "Predicted live"],
        ),
        [144, 181, 182],
    )
    p.page("Results   /   RQ2", "Mask rejection by attack family")
    p.paragraph(
        f"Mask APCER = accepted masks / all masks = {percent(m['APCER3D'])}. Rejection = 1 - mask APCER = {percent(m['mask_rejection'])}. The first four rows are aggregates. The next ten are their component subtypes. N/A means no test images."
    )
    p.table(result_table(m).iloc[2:], [184, 95, 98, 130], h=18)
    p.fig(folder / "groups.png", 163)
    p.paragraph(
        f"The mask acceptance rate minus the print rate is {m['print_gap_pp']:+.3f} percentage points. The corresponding difference from replay is {m['replay_gap_pp']:+.3f} points. Positive values indicate greater mask acceptance. One mask decision moves the mask rate by {100/m['groups']['3D mask']['n']:.3f} percentage points.",
        10,
    )
    p.page("Visual evidence   /   RQ3", "Rejected live images and accepted masks")
    p.paragraph(
        (
            "Top rows show crops. Bottom rows show decision overlays."
            if private
            else "The panels show activation maps. The corresponding crops remain in the private run directory."
        )
        + " Each panel selects errors closest to the threshold first. Where fewer than four exist, the closest correct cases fill the remaining slots.",
        10,
    )
    for nm, title in [("live", "Live images"), ("mask", "3D masks")]:
        p.sub(title)
        p.fig(
            run / f"private_{nm}.png" if private else folder / f"heat_{nm}.png",
            202 if private else 116,
        )
    if not private:
        p.table(
            pd.DataFrame(
                [[r["code"], r["status"], f"{r['score']:.5f}", r["zone"]] for r in ex],
                columns=["Case", "Decision status", "Live score", "Peak grid region"],
            ),
            [56, 170, 105, 177],
            h=16,
            size=8,
        )
    p.paragraph(
        "Grad-CAM [11] weights the final block by the spatial mean of the signed logit gradients, using the accepted side for live and the negative logit for rejection. Each map is normalized separately. Warm colors mark stronger positive support. A blank map has no positive activation.",
        10,
    )
    p.page("Discussion   /   RQ3", "What the errors mean")
    for line in reading(m, ex):
        p.paragraph(line, 10.5)
    p.paragraph(
        "Regions are the strongest cells in a 3 by 3 grid. Inspect the paired original crop before attributing emphasis to a facial feature or background. Selecting the nearest cases can omit mistakes far from the threshold. A heatmap cannot establish cause."
    )
    p.sub("Why the pooled number can mislead")
    p.paragraph(
        f"Masks account for {percent(m['mask_share'])} of test attacks. If mask acceptance alone increased by one percentage point, pooled APCER would rise by {m['mask_share']:.3f} percentage points and ACER by {m['mask_share']/2:.3f} points, where such a change is possible. Thus even a low pooled error can hide a high mask error."
    )
    p.sub("Limitations and consequences")
    p.paragraph(
        "A false rejection locks a genuine user out. A false acceptance admits an attack. ACER weights the two rates equally, although their consequences differ. Multiple stills from a subject can be correlated. Differences in illumination, capture source or device could drive the decisions."
    )
    p.paragraph(
        "This within-corpus experiment gives no guarantee of cross-camera or cross-corpus accuracy. A still cannot establish motion, pulse or depth. Reduced samples add sampling uncertainty. No deployed system was evaluated."
    )
    p.sub("Interpreting the counts")
    p.paragraph(
        f"The detector rejected {m['live']['errors']:,} of {m['live']['n']:,} genuine images and accepted {m['groups']['3D mask']['errors']:,} of {m['groups']['3D mask']['n']:,} masks. These counts depend on the sample composition. The two conditional rates describe how often each group was misclassified.",
        10,
    )
    p.page("References", "Works cited")
    for i, t in enumerate(refs, 1):
        p.paragraph(f"[{i}]  " + t, 10)
    p.paragraph(
        "Dataset documentation and use terms: github.com/ZhangYuanhan-AI/CelebA-Spoof",
        9,
    )
    p.save()
