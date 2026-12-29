"""Figure 1 of the paper (fig_halt_overview.pdf).

Draws three panels from two result files, without recomputing anything:
  results/rebuttal/fixed_test/fixed_test_all.csv          (34_fixed_test.py)
  results/rebuttal/acl_checks/baserate_trainvocab.csv     (28_sensitivity_checks.py)

a  TF-IDF AUC by error category: one AUC over all test reports (mixed), and the
   within-generator AUC, mean of three generators, for the model trained with
   (seen) and without (unseen) that generator.
b  AUC of the generator-only baseline as a share of TF-IDF's above-chance AUC.
c  Fabrication AUC loss (seen minus unseen on the same reports) for five detectors.
Error bars: 95% intervals from 1,000 bootstrap resamples of videos.

    python3 make_fig_halt_overview.py
"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent


def style(base, secondary, tick):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": secondary, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 400, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "lines.linewidth": 1.5,
        "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")

import pandas as pd
F = pd.read_csv(ROOT / 'results/rebuttal/fixed_test/fixed_test_all.csv')
B = pd.read_csv(ROOT / 'results/rebuttal/acl_checks/baserate_trainvocab.csv')
g = lambda d, q: F[(F.detector == d) & (F.quantity == q)].iloc[0]
style(9, 8, 7)
C_MIX, C_SEEN, C_UN = '#7A7A7A', '#1A1A1A', '#C2410C'
AX = {'fabrication': '#7B3294', 'distortion': '#2B8CBE', 'omission': '#1A9850'}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.1, 1.05], wspace=0.75))
ax = axs[0]; cats = [('fabrication', 'Fabr.'), ('omission', 'Omis.'), ('distortion', 'Dist.')]
for i, (q, lab) in enumerate(cats):
    for dx, key, mk, col, ms in [(-0.17, 'pooled_standard_', 'o', C_MIX, 4.5), (0.0, 'seen_', 'D', C_SEEN, 4.2), (0.17, 'unseen_', 's', C_UN, 4.5)]:
        r = g('tfidf', key + q)
        ax.errorbar(i + dx, r.point, yerr=[[r.point - r.ci_low], [r.ci_high - r.point]], fmt=mk, color=col, ms=ms, capsize=0, lw=1, zorder=3)
    print(q, [round(g('tfidf', k + q).point, 3) for k in ('pooled_standard_', 'seen_', 'unseen_')])
ax.axhline(0.5, color='#6B6B6B', lw=0.7, ls=':', zorder=0); ax.text(-0.45, 0.49, 'chance', fontsize=7, color='#6B6B6B', ha='left', va='top')
ax.set_xticks(range(3)); ax.set_xticklabels([c[1] for c in cats]); ax.set_ylim(0.44, 0.93); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel('TF-IDF detector AUC'); ax.set_title('Mixed, seen, unseen', loc='left')
for y, mk, txt, col in [(0.625, '●', 'mixed generators', C_MIX), (0.585, '◆', 'seen generator', C_SEEN), (0.545, '■', 'unseen generator', C_UN)]:
    ax.text(-0.38, y, f'{mk} {txt}', color=col if col != C_MIX else '#6B6B6B', fontsize=7.5, va='center')
ax = axs[1]; order = [('H1', 'fabrication'), ('H5', 'fabrication'), ('H6', 'fabrication'), ('H2', 'distortion'), ('H4', 'distortion'), ('H3', 'omission')]
for i, (t, a) in enumerate(order):
    r = B[B.target == t].iloc[0]
    ax.bar(i, 100 * r.fraction, color=AX[a], width=0.65)
    ax.errorbar(i, 100 * r.fraction, yerr=[[100 * (r.fraction - r.ci_low)], [100 * (r.ci_high - r.fraction)]], color='black', lw=0.8, capsize=0)
ax.set_xticks(range(6)); ax.set_xticklabels([t for t, _ in order]); ax.set_ylim(0, 90); ax.set_xlim(-0.6, 5.6)
for lbl, (t, a) in zip(ax.get_xticklabels(), order): lbl.set_color(AX[a])
ax.set_ylabel("Generator-only share (%)"); ax.set_title('Generator-only baseline', loc='left')
ax = axs[2]; dets = [('tfidf', 'TF-IDF'), ('tfidf_balanced', '+bal'), ('grounded', 'grounded'), ('tfidf+grounded', '+ref'), ('tfidf+grounded_bal', '+ref +bal')]
for i, (d, lab) in enumerate(dets):
    r = g(d, 'loss_fabrication'); v = r.point
    col = C_UN if d == 'tfidf+grounded' else ('#4D4D4D' if d == 'tfidf' else '#9A9A9A')
    ax.barh(i, v, color=col, height=0.62); ax.errorbar(v, i, xerr=[[v - r.ci_low], [r.ci_high - v]], color='black', lw=0.8, capsize=0)
    ax.text(r.ci_high + 0.005, i, f'{v:.3f}', va='center', fontsize=7)
    print(d, round(v, 3))
ax.set_yticks(range(5)); ax.set_yticklabels([l for _, l in dets]); ax.invert_yaxis(); ax.set_xlim(0, 0.18); ax.set_xticks([0, 0.05, 0.10, 0.15])
ax.set_xlabel('Fabrication AUC loss\n(seen minus unseen)'); ax.set_title('Mitigation', loc='left')
for a, l in zip(axs, 'abc'): panel_letter(a, l)
fig.savefig(pathlib.Path(__file__).with_name('fig_halt_overview.pdf'))
plt.close(fig)
