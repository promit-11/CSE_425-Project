"""Recreate the standalone RQ3 analysis from this experiment's saved outputs.

Run: python gradcam_review.py runs-20261227T160453Z-1-001.zip
Requires Python 3.9+ and NumPy. The archive is read in place. No training,
model loading, network access or test inference occurs. The narrative is
specific to this run. Qualitative observations were made by examining the
paired images and overlays in private_live.png and private_mask.png.
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

CACHE_SHA = '17cdff303e72d15fb9720685f13acd01c9d607e937a0a7083fc9f5b80199ca69'
ZONES = ['upper left', 'upper middle', 'upper right', 'middle left',
         'center', 'middle right', 'lower left', 'lower middle', 'lower right']

# Two notes per case. The first describes visible overlap. The second gives
# an interpretation with a limit. No individual or dataset path is included.
CASES = [
    ('L1', 'Hairline above the eyes',
     'The crop shows a front-facing smile. A curved band follows the hairline above the forehead, especially on the viewer’s right. Both eyes and most of the mouth are relatively quiet.',
     'The strongest response follows a natural change in texture. This is the closest live error to the threshold, just 0.00367 below it.'),
    ('L2', 'Profile and nose outline',
     'In this side view, a horizontal band runs above the visible eye. The sharpest point sits on the projecting nose near the right edge. Another band follows the chin.',
     'The brow covers more area than the small nose highlight. The upper-right average alone misses that distinction. Pose and crop position are plausible influences.'),
    ('L3', 'Cap brim across the forehead',
     'A long band tracks the underside of the dark cap across the forehead. The strongest point lies on the left part of the brim. The lower face carries little activation.',
     'This is the clearest example of a non-skin boundary in the four rejections. The map cannot establish what the score would have been without the cap.'),
    ('L4', 'Brim, nose and bright background',
     'A bright horizontal response follows the headwear above the eyes. Smaller patches overlap the lit nose and the pale background at the lower right.',
     'Several contrasting edges coincide with the response. Attributing this rejection to headwear alone would ignore the other active areas.'),
    ('M1', 'Outer edge above the eye',
     'The crop shows a horizontal join across the forehead and folds around the nose. The main hotspot sits on the viewer’s upper left, where the face outline meets the surroundings. The central join is comparatively quiet.',
     'This is the only selected mask whose highest-mean region is in the top row. The visible join did not prevent the live decision.'),
    ('M2', 'Nose fold and jaw outline',
     'Creases run beside the nose and across the lower face. The brightest point follows the left side of the nose in the image. A wider band follows the lower-right jaw edge.',
     'The live map overlaps a visible fold as well as the outer contour. A strong response to a fold does not tell us whether the model recognized it as a mask feature.'),
    ('M3', 'Distributed response around the outline',
     'The angular nose opening, eye areas and outer edges all carry activation. The sharpest point is near the left edge. The region with the highest average is at the lower right.',
     'The response is spread across the crop. Calling this a chin-only decision would miss the eye, nose and border responses.'),
    ('M4', 'Cheek contour and mouth line',
     'The strongest point lies along the cheek outline on the viewer’s left. A horizontal band overlaps the mouth and lower nose. The crop also shows a clear edge across the forehead.',
     'The lower-middle and middle-left regions are almost tied. Their mean activations differ by only 0.00156, so the single winning label is a weak summary.')
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_run(archive):
    with zipfile.ZipFile(archive) as z:
        prefix = 'runs/primary/'
        raw = z.read(prefix + 'private_scores.npz')
        require(hashlib.sha256(raw).hexdigest() == CACHE_SHA,
                'The visual notes apply only to the reviewed score and map cache.')
        metrics = json.loads(z.read(prefix + 'handoff/metrics.json'))
        frozen = json.loads(z.read(prefix + 'freeze.json'))
        marker = json.loads(z.read(prefix + 'TEST_STARTED'))
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        require(str(data['signature']) == marker['signature'] == frozen['signature']
                and frozen == metrics['freeze'], 'Inconsistent run signatures')
        scores, types = data['scores'], data['types']
        maps, indices = data['maps'], data['indices']
    tau = metrics['threshold']
    require(tau == frozen['threshold'] == marker['tau'] == .549, 'Threshold mismatch')
    require(scores.shape == types.shape == (6000,) and maps.shape == (8, 28, 28),
            'Unexpected prediction or map shape')
    errors = (scores >= tau) != (types == 0)
    picked, groups = [], []
    for t, total, count, key in [(0, 1787, 195, 'BPCER'), (10, 306, 51, 'APCER3D')]:
        ix = np.flatnonzero((types == t) & errors)
        require((types == t).sum() == total and len(ix) == count
                and np.isclose(metrics[key], count / total), 'Denominator mismatch')
        nearest = sorted(ix, key=lambda i: (abs(scores[i] - tau), i))[:4]
        picked.extend(nearest)
        groups.append((scores[ix], scores[nearest], total))
    require(np.array_equal(picked, indices), 'Case ordering mismatch')
    require(len(metrics['examples']) == 8, 'Incomplete example list')
    cases = []
    for i, (meta, heat, j) in enumerate(zip(metrics['examples'], maps, picked)):
        means = np.array([a.mean() for r in np.array_split(heat, 3)
                          for a in np.array_split(r, 3, axis=1)])
        winner = int(means.argmax())
        y, x = np.unravel_index(heat.argmax(), heat.shape)
        peak = (int(y >= 10) + int(y >= 19)) * 3 + int(x >= 10) + int(x >= 19)
        require(meta['zone'] == ZONES[winner] and meta['code'] == CASES[i][0]
                and meta['score'] == scores[j] and meta['error']
                and np.isclose(meta['mean_activation'], means.max()), 'Map metadata mismatch')
        cases.append((scores[j], heat, means, winner, peak, x, y))
    return tau, groups, cases


def color(value):
    colors = [(12, 28, 50), (18, 88, 118), (16, 157, 150), (222, 220, 110), (255, 242, 174)]
    k = min(int(value * 4), 3)
    return '#' + ''.join(f'{round(a+(value*4-k)*(b-a)):02x}'
                         for a, b in zip(colors[k], colors[k+1]))


def map_svg(code, heat, means, winner, x, y):
    out = [f'<svg viewBox="0 0 280 280" role="img" aria-label="{code} normalized activation map. Highest mean in the {ZONES[winner]}.">',
           '<rect width="280" height="280" fill="#0c1c32"/><g shape-rendering="crispEdges">']
    for (row, col), v in np.ndenumerate(heat):
        if v > 0:
            out.append(f'<rect x="{10*col}" y="{10*row}" width="10" height="10" fill="{color(float(v))}"/>')
    out.append('</g><g class="regions"><path d="M0 100H280M0 190H280M100 0V280M190 0V280" stroke="#ffffff80"/>')
    edges = [0, 100, 190, 280]
    for i, m in enumerate(means):
        row, col = divmod(i, 3)
        a, b = edges[col], edges[row]
        w, h = edges[col+1]-a, edges[row+1]-b
        if i == winner:
            out.append(f'<rect x="{a+2}" y="{b+2}" width="{w-4}" height="{h-4}" stroke="#ffffff" stroke-width="4" fill="none"/>')
        out.append(f'<g transform="translate({a+w/2} {b+h/2})"><rect x="-32" y="-14" width="64" height="28" fill="#081629e6" rx="5"/><text text-anchor="middle" fill="white" y="6" font-size="17">{m:.3f}</text></g>')
    out.append(f'</g><g class="peak" transform="translate({10*x+5} {10*y+5})"><circle r="9" stroke="#091d33" stroke-width="6" fill="none"/><circle r="9" stroke="white" stroke-width="3" fill="none"/></g></svg>')
    return ''.join(out)


def card(i, case, tau):
    score, heat, means, winner, peak, x, y = case
    code, title, observed, reading = CASES[i]
    return f"""<article>
    <header><b>{code}</b><h3>{title}</h3></header>
    <div class="pair"><figure>{map_svg(code, heat, means, winner, x, y)}
    <figcaption>Highest mean · <strong>{ZONES[winner]}</strong><br>Brightest point · <strong>{ZONES[peak]}</strong></figcaption></figure>
    <div><div class="score">Score <strong>{score:.5f}</strong> &nbsp; Δ <strong>{score-tau:+.5f}</strong></div>
    <p>{observed}</p><p>{reading}</p></div></div></article>"""


def histogram(scores, selected, total, tau, title):
    bins = np.linspace(0, 1, 21)
    counts, _ = np.histogram(scores, bins)
    cases, _ = np.histogram(selected, bins)
    ymax = max(counts)
    out = [f'<div class="hist"><h3>{title}</h3><p><b>{len(scores)} / {total:,}</b> errors · median error score <b>{np.median(scores):.3f}</b></p>',
           '<svg viewBox="0 0 460 161" role="img" aria-label="Distribution of error scores. Each bar spans 0.05.">',
           f'<path d="M20 125H440 M20 25H440" stroke="#c1d0d7" stroke-dasharray="3 3"/><text x="20" y="16">{ymax} images</text>']
    for i, (c, sel) in enumerate(zip(counts, cases)):
        y = 125-100*c/ymax
        out.append(f'<g><title>{i*.05:.2f} to {(i+1)*.05:.2f} · {c} errors, {sel} shown</title><rect x="{20+21*i}" y="{y}" width="18" height="{100*c/ymax}" fill="#4c657d"/>')
        if sel:
            out.append(f'<rect x="{20+21*i}" y="{y}" width="18" height="{100*sel/ymax}" fill="#c14a20"/>')
        out.append('</g>')
    x = 20+420*tau
    out.append(f'<path d="M{x} 20V128" stroke="#10334e" stroke-width="1.5" stroke-dasharray="4 3"/><text x="{x}" y="15" text-anchor="middle">τ {tau:.3f}</text>')
    out.extend(f'<text x="{20+420*t}" y="145" text-anchor="middle">{t:g}</text>' for t in [0,.25,.5,.75,1])
    out.append(f'</svg><small>Selected scores {selected.min():.5f}–{selected.max():.5f} · {sum(abs(scores-tau)<=.05)} of {len(scores)} errors within 0.05 of τ</small></div>')
    return ''.join(out)


STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6f8;color:#142e44;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1230px;margin:auto;padding:36px 32px 54px}
h1,h2,h3,p,figure{margin:0}
h1{font:600 clamp(2rem,4vw,3.6rem)/1.12 Georgia,serif;letter-spacing:-.035em;margin:12px 0 16px}
h2{font-size:1.5rem;line-height:1.2;letter-spacing:-.03em;margin:32px 0 9px}
h3{font-size:1.1rem;line-height:1.25}
p{margin-top:9px}
.lead{max-width:950px;font-size:1.07rem}
.eyebrow{font-size:.78rem;color:#09685f;font-weight:750;letter-spacing:.12em;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:14px}
article,.hist,.tool,details{background:white;border:1px solid #d6dfe6;border-radius:12px;padding:19px}
.hist{padding:17px 22px}.hist svg{width:100%;max-height:185px;margin:8px auto 0;fill:#405b71;font-size:13px}
.hist p{font-size:.96rem}.hist small,figcaption,footer{color:#486076;font-size:.82rem}
.key{margin-top:12px;font-size:.9rem;color:#324c5f}
.key b{color:#a93912}
.tool{display:flex;align-items:center;flex-wrap:wrap;gap:9px;padding:12px 15px;margin-top:19px;position:sticky;top:0;z-index:2;box-shadow:0 3px 8px #102e4410}
button{padding:9px 13px;border:1px solid #cbd9df;border-radius:7px;font:600 .9rem system-ui;color:#183751;background:#fff;cursor:pointer}
button[aria-pressed=true]{background:#11354b;color:white;border-color:#11354b}
button:focus-visible{outline:3px solid #ee8230}
.legend{margin-left:auto;display:flex;align-items:center;gap:9px;font-size:.84rem}
.scale{height:11px;width:108px;border-radius:3px;background:linear-gradient(90deg,#0c1c32,#125876,#109d96,#dedc6e,#fff2ae)}
#helper{flex-basis:100%;font-size:.88rem;color:#36576d}
.regions,.peak{display:none}
body[data-mode=regions] .regions,body[data-mode=peak] .peak{display:block}
header{display:flex;align-items:center;gap:11px;margin-bottom:14px}
header b{font-size:.93rem;background:#def3ee;color:#045853;padding:4px 9px;border-radius:5px}
.masks header b{background:#ffede4;color:#993512}
.pair{display:grid;grid-template-columns:39% minmax(0,1fr);gap:17px;font-size:.94rem}
figure svg{width:100%;display:block;border-radius:5px}
figcaption{margin-top:8px;line-height:1.65}
.score{color:#254f67;font-size:.86rem}
.pair p+p{color:#425d71}
details{margin:24px 0 16px}summary{cursor:pointer;font-weight:700}
footer{margin-top:23px}
@media(max-width:1040px){.grid{grid-template-columns:1fr}.pair{grid-template-columns:min(32%,230px) 1fr}}
@media(max-width:610px){main{padding:20px 14px}.pair{grid-template-columns:1fr}figure{max-width:255px;margin:auto;width:100%}article,.hist{padding:14px}.tool{gap:6px;position:static}.legend{margin:0}button{padding:7px 9px;font-size:.82rem}}
@media print{.tool{position:static;box-shadow:none}.tool button{display:none}article,.hist,details{break-inside:avoid}h2{break-after:avoid}main{padding:0}.grid{display:block}article,.hist{margin:10px 0}body{font-size:11pt;background:white}.pair{grid-template-columns:170px 1fr}body{-webkit-print-color-adjust:exact;print-color-adjust:exact}}
"""
SCRIPT = """
const tips={
 raw:"Each map has its own scale. A brighter area indicates a stronger positive response within that map.",
 regions:"The white outline marks the highest mean. Each number is the mean activation of one region on the 0–1 scale.",
 peak:"The ring marks the single highest value on the 28 × 28 map. Compare its location with the highest-mean region."
};
const buttons=document.querySelectorAll('button');
for(const button of buttons) button.addEventListener('click',()=>{
 document.body.dataset.mode=button.value;
 for(const other of buttons) other.setAttribute('aria-pressed',String(other===button));
 document.getElementById('helper').textContent=tips[button.value];
});
"""


def build(tau, groups, cases):
    hist = ''.join(histogram(*g, tau, title) for g,title in zip(groups,
                   ['Live faces rejected', '3D masks accepted']))
    cards = [card(i, case, tau) for i, case in enumerate(cases)]
    different_ids = [CASES[i][0] for i,c in enumerate(cases) if c[3] != c[4]]
    different = ', '.join(different_ids[:-1]) + ' and ' + different_ids[-1]
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grad-CAM failure analysis · CSE425</title><style>{STYLE}</style></head>
<body data-mode="raw"><main>
<div class="eyebrow">CSE425 &nbsp; / &nbsp; RQ3 &nbsp; / &nbsp; CelebA-Spoof</div>
<h1>Where the liveness detector failed</h1>
<p class="lead">The CNN rejected <strong>10.912% of live images</strong> and accepted <strong>16.667% of 3D masks</strong>. Mask acceptance was 5.755 percentage points higher. More live images failed in absolute numbers because the test set contained many more live images than masks.</p>
<h2>How typical are these eight errors?</h2>
<p>The notebook selected the four errors nearest the frozen threshold in each group. A score of 0.549 or higher means live. Each chart shows counts of errors by live score. The vertical scales differ.</p>
<div class="grid">{hist}</div>
<div class="key"><b>Orange</b> marks the four selected errors in each chart. The remaining errors appear in blue. Each bin spans 0.05. The dashed line marks the frozen threshold.</div>
<p class="lead">Most mistakes were farther from the threshold. <strong>183 of 195</strong> rejected live images and <strong>47 of 51</strong> accepted masks were more than 0.05 away. The eight maps cover only borderline decisions. No maps were saved for the other errors.</p>
<div class="tool" role="group" aria-label="Map view">
<button value="raw" aria-pressed="true">Heatmaps</button>
<button value="regions" aria-pressed="false">Region means</button>
<button value="peak" aria-pressed="false">Brightest point</button>
<div class="legend">0 <span class="scale"></span> 1 &nbsp; per map</div>
<div id="helper" aria-live="polite">Each map has its own scale. A brighter area indicates a stronger positive response within that map.</div></div>
<h2>Four rejected live faces</h2>
<p>All four highest-mean regions fall in the top row. In L1, L3 and L4, a hairline or headwear edge stands out. Δ is the live score minus 0.549. Left and right refer to the viewer’s perspective.</p>
<div class="grid">{''.join(cards[:4])}</div>
<h2>Four accepted 3D masks</h2>
<p>Three highest-mean regions fall in the bottom row. Small hotspots also appear near facial folds and outer edges. Visible seams remained in images the model accepted.</p>
<div class="grid masks">{''.join(cards[4:])}</div>
<h2>What the maps support</h2>
<p class="lead">Both groups show responses along boundaries. A cap brim on a live face and a fold on a mask can each coincide with a wrong decision. This suggests checking how much the model relies on contrast and framing. The maps alone cannot establish cause or show how often this pattern occurs across the test set.</p>
<p class="lead">In <strong>{different}</strong>, the brightest point lies outside the region with the largest average. This distinction matters especially for narrow ridges and isolated spots. A single region label can hide both.</p>
<details open><summary>How to read and verify the analysis</summary>
<p><strong>Map target.</strong> The notebook used the last convolutional activation after ReLU and before the last pooling step. It differentiated the negative live logit for rejected faces and the positive live logit for accepted masks. These maps show support for each predicted decision. The two groups use opposite targets.</p>
<p><strong>Region calculation.</strong> The 28 × 28 maps were normalized separately. Rows and columns were split into 10, 9 and 9 cells, exactly as in the notebook. The region label uses the highest mean of the nine blocks. The peak uses the single largest array value. Neither measures causal influence or calibrated confidence.</p>
<p><strong>Selection and scope.</strong> The unit is one image. The distance of 0.05 is descriptive and does not change any decision. Results use the saved primary test scores, with no second inference or threshold selection. The full test set contains 6,000 images, including 1,787 live images and 306 type-10 masks. Other attack types are outside this comparison.</p>
<p><strong>Evidence.</strong> The visual notes describe the corresponding private crops and overlays. This page contains only activation maps and summaries. Keep the original panels private. The companion Python script verifies the cache, case order, decision labels, example scores and region means before rebuilding this page.</p></details>
<footer>Grad-CAM analysis notes · Frozen epoch 30 · Threshold 0.549 · Primary run · Standalone offline view</footer>
</main><script>{SCRIPT}</script></body></html>"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Original runs ZIP, including private_scores.npz')
    parser.add_argument('--out', type=Path, default=Path('CSE425_GradCAM_Review.html'))
    args = parser.parse_args()
    page = build(*read_run(args.archive))
    with args.out.open('x', encoding='utf-8') as dest:
        dest.write(page)
    print('Checked 6,000 predictions and eight saved maps. Created', args.out)
