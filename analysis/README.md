# Grad-CAM failure analysis

The evaluation saved four incorrectly rejected live images and four incorrectly accepted masks closest to the frozen threshold within their respective groups. The figures below contain normalized activation maps. The source crops stay private.

[Interactive review](CSE425_GradCAM_Review.html) · [Case measurements](../results/example_notes.csv)

Download the HTML file and open it locally to switch between heatmaps, region means and the brightest point. The HTML works offline.

## Rejected live images

![Activation maps for the four rejected live cases](../results/heat_live.png)

All four highest-mean regions are in the upper row. The hairline in L1 and headwear edges in L3 and L4 coincide with strong responses. L2 also has a sharp response at the nose outline.

## Accepted masks

![Activation maps for the four accepted masks](../results/heat_mask.png)

Three of the four highest-mean regions are in the lower row. Narrow spots near the nose and outer contours are also visible. A localized peak can differ from a region average. M4 has two nearly tied regions.

## Limits and verification

Maps target the negative live logit for rejected faces and the positive live logit for accepted masks. Brightness is relative to each map. The maps cannot establish what caused a decision. The eight selected examples are close to the threshold by design. In the full error set, 183 of 195 live rejections and 47 of 51 accepted masks were more than 0.05 from it.

To verify the maps against the original private archive, install NumPy and run this from the repository root. The script validates the saved prediction cache and writes a new page without model inference. The visual notes refer to this primary run only.

```bash
python analysis/gradcam_review.py "/path/to/original-runs.zip" --out review-local.html
```
