#!/usr/bin/env python3
"""Figure 1: the HALT pipeline. Top band inherited; bottom band is this paper.
All connectors are orthogonal and anchored to box edges, so every arrow
starts and ends exactly on the box it names."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams['font.family'] = 'DejaVu Sans'
INK, ACC = '#16334f', '#2d5d8a'
TAN, TAN_E, TAN_T = '#f6ebdd', '#b5844e', '#7a5428'
BAND_A, BAND_B = '#eef4f9', '#f8fbfd'
FILL, FILL_HI, EDGE = '#dde8f3', '#c3d7ea', '#7fa3c4'
TRAIN, TEST = '#a9c3dc', ACC

W, H = 140, 112
fig = plt.figure(figsize=(7.0, 5.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

FS, FS_T = 6.8, 7.6

def band(y0, y1, colour, title, sub):
    ax.add_patch(FancyBboxPatch((2, y0), W - 4, y1 - y0, boxstyle='round,pad=0,rounding_size=1.5',
                                fc=colour, ec='#b7cde1', lw=0.9, zorder=0))
    t = ax.text(5, y1 - 3.6, title, fontsize=9.5, style='italic', weight='bold',
                color=INK, va='center')
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(ax.transData.inverted())
    ax.text(bb.x1 + 1.2, y1 - 3.6, sub, fontsize=9.5, weight='bold', color=INK, va='center')
    ax.plot([5, W - 5], [y1 - 6.8, y1 - 6.8], color='#b7cde1', lw=0.8, zorder=1)

def box(x, y, w, h, fill=FILL, edge=EDGE, lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2',
                                fc=fill, ec=edge, lw=lw, zorder=2))
    return dict(x=x, y=y, w=w, h=h, l=x, r=x + w, b=y, t=y + h, cx=x + w/2, cy=y + h/2)

def text_box(x, y, w, h, lines, **kw):
    b = box(x, y, w, h, **kw)
    ax.text(b['cx'], b['cy'], '\n'.join(lines), ha='center', va='center',
            fontsize=FS, color=INK, linespacing=1.45, zorder=3)
    return b

def step_box(n, x, y, w, h, title, lines, fill=FILL_HI, edge=ACC, colour=ACC, body_top=None):
    b = box(x, y, w, h, fill=fill, edge=edge, lw=1.3)
    ty = b['t'] - 3.3
    ax.text(x + 3.4, ty, str(n), fontsize=7, weight='bold', color='white', ha='center',
            va='center', zorder=5, bbox=dict(boxstyle='circle,pad=0.22', fc=colour, ec='none'))
    ax.text(x + 6.4, ty, title, fontsize=FS_T, weight='bold', color=INK, va='center', zorder=5)
    if lines:
        top = ty - 3.0 if body_top is None else body_top
        mid = (top + b['b'] + 1.0) / 2
        ax.text(b['cx'], mid, '\n'.join(lines), ha='center', va='center',
                fontsize=FS, color=INK, linespacing=1.5, zorder=3)
    return b

def route(pts, colour=ACC, lw=1.1, label=None, lpos=None, lha='left'):
    """Orthogonal polyline; arrowhead on the final segment only."""
    xs, ys = zip(*pts[:-1])
    if len(pts) > 2:
        ax.plot(xs, ys, color=colour, lw=lw, solid_joinstyle='miter',
                solid_capstyle='butt', zorder=4)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=8,
                                 color=colour, lw=lw, shrinkA=0, shrinkB=0.4, zorder=4))
    if label:
        ax.text(*lpos, label, fontsize=6.8, style='italic', color=colour, ha=lha,
                va='center', zorder=5)

# ============================================================ inherited
band(86, 109, BAND_A, 'Inherited:', 'corpus, panel protocol, human subset')
bw, gap, y0, bh = 22.4, 4.5, 88.5, 11.5
labels = [['807 UCF-Crime', 'videos + UCA', 'reference annot.'],
          ['3 source LLMs', '\u00d7 8 prompting', 'strategies'],
          ['19,361 reports', '21.8M words', 'fully crossed'],
          ['cross-judging panel', '2 of 3 judges,', 'no self-evaluation'],
          ['38,722 per-judge', 'H1\u2013H6 verdicts']]
I = [text_box(5 + k * (bw + gap), y0, bw, bh, L) for k, L in enumerate(labels)]
for a, b in zip(I, I[1:]):
    route([(a['r'], a['cy']), (b['l'], b['cy'])])

# human subset in the gap between bands
hs = text_box(80, 73.2, 27, 7.4, ['130-report subset', '2 human raters'], fill='#eef3f8')
route([(I[2]['cx'], I[2]['b']), (I[2]['cx'], hs['cy']), (hs['l'], hs['cy'])],
      label='stratified', lpos=(I[2]['cx'] - 1.2, 79.5), lha='right')

# ============================================================ this paper
band(2, 70, BAND_B, 'This paper:', 'labels, splits, detectors, diagnosis')
row_t = 61.0
s1 = step_box(1, 111, 38, 24, row_t - 38, 'Labels',
              ['two-judge', 'conjunction', '+ per-type', 'reliability tiers', '', 'H1 excluded', '($\\kappa$ = 0.15)'])
s2 = step_box(2, 68, 33, 38, row_t - 33, 'Video-disjoint splits', None)
s3 = step_box(3, 37, 40, 26, row_t - 40, 'Detectors',
              ['surface \u00b7 TF-IDF', 'embedding', 'reference-grounded', 'entailment', 'fine-tuned encoders'])
s4 = step_box(4, 5, 23.5, 27, row_t - 23.5, 'Scoring',
              ['per-type AUC', '', 'macro and', 'macro-hq', '', 'bootstrap CI', 'on the', 'fabrication gap'])

# split grids inside step 2: rows = source LLMs, cols = video-by-strategy conditions
def grid(x, y, name, rule):
    cw, ch = 1.9, 1.35
    for r in range(3):
        for c in range(8):
            st = rule(r, c)
            fc = {'train': TRAIN, 'test': TEST, 'none': 'white'}[st]
            ax.add_patch(Rectangle((x + c * cw, y + (2 - r) * ch), cw, ch, fc=fc,
                                   ec='white' if st != 'none' else '#c9d6e3', lw=0.4, zorder=4))
    ax.text(x + 4 * cw, y - 1.6, name, fontsize=6.5, color=INK, ha='center', va='center', zorder=5)

gx1, gx2 = s2['l'] + 2.6, s2['l'] + 20.6
grid(gx1, 48.5, 'standard',          lambda r, c: 'test' if c >= 6 else 'train')
grid(gx2, 48.5, 'held-out strategy', lambda r, c: 'test' if c >= 4 else 'train')
grid(gx1, 39.0, 'held-out source',   lambda r, c: 'test' if r == 2 else 'train')
grid(gx2, 39.0, 'strict',
     lambda r, c: 'test' if (r == 2 and c >= 6) else ('train' if (r < 2 and c < 6) else 'none'))
# legend
lx, ly = s2['l'] + 6.5, 35.3
for k, (nm, fc) in enumerate([('train', TRAIN), ('test', TEST), ('unused', 'white')]):
    ax.add_patch(Rectangle((lx + k * 10, ly - 0.6), 1.9, 1.3, fc=fc, ec='#9fb4c8', lw=0.4, zorder=4))
    ax.text(lx + k * 10 + 2.7, ly + 0.05, nm, fontsize=6.3, color=INK, va='center', zorder=5)

# inherited -> labels
route([(I[4]['cx'], I[4]['b']), (I[4]['cx'], s1['t'])])
route([(hs['r'], hs['cy']), (s1['l'] + 5, hs['cy']), (s1['l'] + 5, s1['t'])],
      label='calibrates', lpos=(hs['r'] + 0.8, hs['cy'] + 1.6))

# main chain, right to left
y_chain = 51.0
for a, b in [(s1, s2), (s2, s3), (s3, s4)]:
    route([(a['l'], y_chain), (b['r'], y_chain)])

# base-rate control: fed by the same splits, scored alongside the detectors
ctl = box(37, 23.5, 26, 13, fill=TAN, edge=TAN_E, lw=1.3)
ax.text(ctl['cx'], ctl['t'] - 3.3, 'Base-rate control', fontsize=FS_T, weight='bold',
        color=TAN_T, ha='center', va='center', zorder=5)
ax.text(ctl['cx'], ctl['b'] + 5.0, 'source identity only,\nno report text',
        fontsize=FS, color=TAN_T, ha='center', va='center', linespacing=1.45, zorder=5)
yc = 28.5
route([(s2['cx'], s2['b']), (s2['cx'], yc), (ctl['r'], yc)], colour=TAN_E,
      label='same splits', lpos=(ctl['r'] + 2, yc + 1.8))
route([(ctl['l'], yc), (s4['r'], yc)], colour=TAN_E)
ax.text(s2['cx'] + 2, 29.0, 'how much of the signal is the\nsource LLM, not the claim?',
        fontsize=6.6, style='italic', color=TAN_T, va='center', zorder=5)

# findings
fb = box(5, 3.2, 130, 16.3, fill='white', edge='#c9d9e8', lw=0.8)
route([(s4['cx'], s4['b']), (s4['cx'], fb['t'])])
ax.text(8, 16.9, 'Findings', fontsize=FS_T, weight='bold', color=INK, va='center', zorder=5)
rows = [('RQ1\u2013RQ2', 'detection degrades under source shift; fabrication labels lose two to three times the AUC'),
        ('RQ3', 'base rate alone, with no report text, gives 70\u201373% of the fabrication signal vs. 13% on omission'),
        ('RQ4', 'grounding recovers binary detection; entailment does not close the omission gap'),
        ('RQ5', 'panel labels track report length; no self-evaluation confounds source LLM with judge pair')]
for k, (tag, txt) in enumerate(rows):
    yy = 16.9 - (k + 1) * 2.75
    ax.text(8, yy, tag, fontsize=7.0, weight='bold', color=ACC, va='center', zorder=5)
    ax.text(21, yy, txt, fontsize=7.0, color=INK, va='center', zorder=5)

fig.savefig('fig_pipeline.pdf')
fig.savefig('fig_pipeline.png', dpi=300)
fig.savefig('fig_pipeline.svg')
print('ok')
