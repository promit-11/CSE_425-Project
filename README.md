# Face Liveness Detection with 3D-Mask Rejection

> **Private course repository.** The report and LaTeX source contain student IDs and university email addresses. Keep this copy within the course team.

**CSE425 / EEE474 · Neural Networks · BRAC University**

[IEEE report](report/report.pdf) · [LaTeX source](report/latex/) · [Open in Colab](https://colab.research.google.com/github/promit-11/CSE_425-Project/blob/main/notebooks/CSE425_CelebA_Pack.ipynb) · [Metrics](results/metrics.json) · [Grad-CAM analysis](analysis/README.md) · [Team](CONTRIBUTIONS.md)

Can a small CNN distinguish live faces from print, replay and mask attacks using a single RGB crop? At a threshold of **0.549**, selected on validation data, the model rejected **255 of 306 3D masks**. It also rejected 195 of 1,787 genuine presentations. Replay attacks had the highest acceptance rate at 36.066%.

## Reproduce the test table without a GPU

From the repository root, use Python 3. The table and result checks need only the standard library.

```bash
python -m src.table
python -m unittest discover -s tests -p "test_results.py" -v
```

The first command prints the recorded test table without loading the dataset, running the network or changing the frozen threshold. The second checks the counts, validation history, test curve and saved examples.

## Frozen test results

One labeled still image counts as one presentation. The decision is live when the score is at least 0.549. The test set contains 6,000 images.

| Measurement | Count | Rate |
|---|---:|---:|
| Live images rejected (BPCER) | 195 / 1,787 | 10.912% |
| All attacks accepted (APCER) | 1,243 / 4,213 | 29.504% |
| Mean of BPCER and APCER (ACER) | — | **20.208%** |
| 3D masks accepted (APCER3D) | 51 / 306 | 16.667% |
| 3D masks rejected | 255 / 306 | **83.333%** |
| Accuracy | 4,562 / 6,000 | 76.033% |

| Attack family | Accepted | APCER |
|---|---:|---:|
| Print | 390 / 1,368 | 28.509% |
| Paper cut | 340 / 1,258 | 27.027% |
| Replay | 462 / 1,281 | 36.066% |
| 3D mask | 51 / 306 | 16.667% |

All four families contribute to pooled APCER. Type 10 is also measured separately. In [errors.csv](results/errors.csv), the 3D mask label appears once as a family and once as its only subtype. Count those 306 images only once.

![Frozen operating point on the test error curve and score distributions](results/error_curve.png)

The test error curve describes the trade-off at different thresholds. The selected operating point came from validation. Validation ACER was 6.042%, compared with 20.208% on test. This difference limits conclusions about generalization to new capture conditions. The experiment measures a sampled, within-corpus protocol.

## Why CelebA-Spoof?

The comparison requires live faces, print, replay and 3D masks under the same decision rule. Replay-Attack and CASIA-FASD cover print and replay, while 3DMAD focuses on masks. Using different datasets for different attack types would make it harder to separate camera and dataset effects from the effect of the attack itself.

WMCA also supports several attack types. CelebA-Spoof provided the RGB images, face boxes, subject IDs and subtype labels needed for this experiment in one release. We prepared the 112 × 112 crops locally and used an instructor-approved sample of 20,499 images to fit free Colab resources. [Section III of the report](report/report.pdf) explains the selection and exclusions.

## Data and protocol

| Split | Images | Subject IDs | Live | Attacks | 3D masks |
|---|---:|---:|---:|---:|---:|
| Training | 11,999 | 5,754 | 3,932 | 8,067 | 1,044 |
| Validation | 2,500 | 828 | 825 | 1,675 | 198 |
| Test | 6,000 | 941 | 1,787 | 4,213 | 306 |

The original release supplied train and test lists. This course experiment reserved one ninth of eligible training IDs for validation with seed 425. Each identity belongs to a single split. Image counts reflect the sample used in this study.

- The audit omitted 2,022 conflicting training annotations and 216 training entries from three IDs shared with test. It retained the test membership.
- After sampling, one training crop exactly matched a validation crop. Removing the training copy left zero cross-split ID or exact RGB overlaps. Three within-training repeats remained. Hash checks cannot detect every similar image or mislabeled subject.
- Supplied bounding boxes use the 224-pixel coordinate system. Crops are resized to 112 × 112 and scaled to [0, 1]. Only training uses horizontal flips and brightness changes.

[Split counts](results/splits.csv) · [Subtype counts](results/counts.csv) · [Layer sizes](results/layers.csv) · [Epoch history](results/history.csv)

## Model and validation

Three 3 × 3 convolutions produce 16, 32 and 64 channels. ReLU and 2 × 2 max pooling follow each convolution. A linear layer maps 12,544 features to a logit. The CNN has **36,129 trainable parameters**. Training uses binary cross-entropy with logits, Adam, learning rate 0.001 and batches of 64.

After each epoch, validation ACER is minimized over 1,001 thresholds from 0 to 1 in steps of 0.001. Ties favor the value closest to 0.5, then the higher threshold. The first epoch with the lowest ACER wins. Patience was 10 epochs. The best epoch was 30, when training reached its limit. The test routine locks the checkpoint and caches scores for later analysis.

![Training loss, validation loss and validation error rates over 30 epochs](results/training.png)

## What the detector missed

The [eight-case analysis](analysis/README.md) covers four rejected live images and four accepted 3D masks closest to the decision threshold in their respective groups. These cases illustrate borderline errors. Of the 51 accepted masks, 47 scored more than 0.05 above the threshold.

## Reproduce the experiment

Obtain the full 44-entry annotations and images from the [official CelebA-Spoof release](https://github.com/ZhangYuanhan-AI/CelebA-Spoof). Follow its research agreement. Keep the dataset, face crops, raw scores, model checkpoints and executed notebooks private. Use a cloud runtime only if authorized.

### 1. Prepare the dataset locally

Run these commands from the repository root. Replace the example path with the folder containing both **Data** and **metas**. Review the audit output before creating the pack.

```bash
python -m pip install numpy "pillow>=10"
python Prepare_CelebA425_v3.py "/path/to/CelebA_Spoof" --audit-only
python Prepare_CelebA425_v3.py "/path/to/CelebA_Spoof" --exclude-conflicts
```

### 2. Run in Google Colab

1. Put the intact `celeba425.pack.zip` in `MyDrive/CSE425_CelebA/` on Google Drive.
2. Open the [Colab notebook](https://colab.research.google.com/github/promit-11/CSE_425-Project/blob/main/notebooks/CSE425_CelebA_Pack.ipynb). Run sections 1–3. Check that the crops show the faces clearly.
3. Select **CROPS_CONFIRMED**, rerun the confirmation cell, then run sections 4–8. The pause at section 3 is intentional.
4. After a disconnect, use the same run name, pack and settings. Training resumes from its checkpoint. Completed evaluations reuse their saved scores.

### Local Python alternative

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.runner celeba425.pack.zip --run private/reproduction
python -m src.runner celeba425.pack.zip --run private/reproduction --evaluate
```

The first runner command trains the CNN and freezes the best validation checkpoint. The second evaluates that checkpoint and writes a run summary. A new run can differ across hardware and software versions.

## Reports and source files

The [source code](src/) covers data preparation, model training, evaluation, visualization and automatic PDF generation. The [IEEE paper](report/report.pdf) presents the original experiment and the interpretation of its results. Its [editable LaTeX files](report/latex/) include all seven figures and references.

Each evaluation produces a separate `CSE425_Handoff.zip` with a run summary, tables, charts and activation maps. It excludes the original face crops, model weights and private score cache. Keep new outputs in their own run directory to preserve the published results.

## References

- Zhang et al., [CelebA-Spoof](https://arxiv.org/abs/2007.12342), ECCV 2020, especially Figure 3 for attack families.
- Selvaraju et al., [Grad-CAM](https://doi.org/10.1109/ICCV.2017.74), ICCV 2017.
- Moin Mostakim, *Face liveness detection with 3D-mask rejection*, BRAC University CSE425 / EEE474 assignment, Algorithms 1–3.
