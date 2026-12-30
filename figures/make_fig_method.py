"""Figure 2 of the paper (fig_method.pdf): the overview diagram of the methodology.

A schematic; it reads no data.

    python3 make_fig_method.py
"""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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

from matplotlib.patches import FancyArrowPatch, Rectangle
style(8, 7.5, 7)
B, M, S = 8, 7.5, 7
K, W_, G1, G2 = "#000000", "#ffffff", "#d9d9d9", "#f2f2f2"
LW_P, LW_B, LW_A = 1.2, 0.9, 1.1

fig = plt.figure(figsize=(7.2, 4.5))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 62.8); ax.axis("off")

def panel(x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, fc=W_, ec=K, lw=LW_P))
    ax.add_patch(Rectangle((x, y + h - 3.4), w, 3.4, fc=G1, ec=K, lw=LW_P))
    ax.text(x + w / 2, y + h - 1.7, title, fontsize=B, weight="bold", color=K, ha="center", va="center")

def box(x, y, w, h, lines, fc=W_, lh=2.4):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=K, lw=LW_B))
    n = len(lines); y0 = y + h / 2 + (n - 1) * lh / 2
    for i, (t, size, bold) in enumerate(lines):
        ax.text(x + w / 2, y0 - i * lh, t, fontsize=size, color=K, weight="bold" if bold else "normal", ha="center", va="center")

def line(xs, ys):
    ax.plot(xs, ys, color=K, lw=LW_A, solid_capstyle="butt")

def arrow(p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=10, lw=LW_A, color=K, shrinkA=0, shrinkB=0))

TOP, BOT = 62.3, 11.0
# ---- column 1: data and annotation
panel(0.5, BOT, 40, TOP - BOT, "DATA & ANNOTATION")
DY, DH = 50.2, 6.9
box(2.0, DY, 9.8, DH, [("807 videos", S, False), ("+ UCA", S, False), ("annotations", S, False)], lh=2.0)
box(13.3, DY, 16.0, DH, [("3 generators", S, True), ("× 8 strategies", S, False), ("Claude · GPT · Gemini", S, False)], lh=2.0)
box(30.8, DY, 8.6, DH, [("19,361", S, True), ("reports", S, True)], lh=2.2)
arrow((11.8, DY + DH / 2), (13.3, DY + DH / 2)); arrow((29.3, DY + DH / 2), (30.8, DY + DH / 2))

# prompting strategies box, feeding the generators
SY, SH = 34.9, 13.6
TOPS = SY + SH
ax.add_patch(Rectangle((2.0, SY), 31.6, SH, fc=W_, ec=K, lw=LW_B))
ax.text(17.8, TOPS - 1.6, "8 prompting strategies", fontsize=S, weight="bold", color=K, ha="center", va="center")
cols = [(9.9, "Single-turn", ["zero-shot", "chain-of-thought", "meta-prompting", "self-consistency"]),
        (25.7, "Multi-turn", ["sequential", "ReAct", "least-to-most", "iterative refinement"])]
for xc, head, items in cols:
    ax.text(xc, TOPS - 4.0, head, fontsize=S, weight="bold", color=K, ha="center", va="center")
    for j, it in enumerate(items):
        ax.text(xc, TOPS - 6.2 - j * 1.9, it, fontsize=S, color=K, ha="center", va="center")
line([17.8, 17.8], [SY + 0.8, TOPS - 3.1])
arrow((21.3, TOPS), (21.3, DY))

# reports down to labels
arrow((35.1, DY), (35.1, 33.6))
ax.add_patch(Rectangle((1.5, 12), 38, 21.6, fc=G2, ec=K, lw=LW_B))
ax.text(2.5, 32.6, "Panel labels (six error types)", fontsize=B, weight="bold", color=K, va="top")
for i, (name, hs) in enumerate([("Fabrication", "H1 · H5 · H6"), ("Omission", "H3"), ("Distortion", "H2 · H4")]):
    box(3.0, 24.4 - i * 5.9, 35.0, 5.1, [(name, M, True), (hs, S, False)], lh=2.1)
arrow((40.5, 36.6), (43, 36.6))

# ---- column 2: detectors
panel(43, BOT, 30, TOP - BOT, "HALLUCINATION DETECTORS")
X0, Wd, H, GAP, YTOP = 44.2, 24.6, 9.0, 2.6, 57.2
BUSX = 70.6
dets = [("Text-blind baselines", ["generator-only · strategy-only"]),
        ("Logistic regression", ["TF-IDF · grounded features"]),
        ("Fine-tuned encoders", ["DeBERTa-v3 · ModernBERT"]),
        ("Zero-shot Qwen", ["Qwen3.8 · 27B"])]
ys = []
for i, (name, subs) in enumerate(dets):
    y = YTOP - (i + 1) * H - i * GAP
    box(X0, y, Wd, H, [(name, M, True)] + [(s, S, False) for s in subs], lh=2.5)
    yc = y + H / 2; ys.append(yc)
    line([X0 + Wd, BUSX], [yc, yc])
line([BUSX, BUSX], [ys[-1], ys[0]])
ymid = (ys[0] + ys[-1]) / 2
line([BUSX, 73], [ymid, ymid])
arrow((73, ymid), (75.5, ymid))

# ---- column 3: analyses
panel(75.5, BOT, 24, TOP - BOT, "ANALYSES")
for i, (n, t, subs) in enumerate([(1, "Generator and strategy", ["Fixed-test scoring", "Exact split of mixed AUC", "Seen vs unseen loss"]),
                                  (2, "Annotation design", ["One external judge", "Full and capped reports"]),
                                  (3, "Mitigation", ["Reference conditioning", "Prevalence balancing"])]):
    y = 45.0 - i * 15.6
    ax.add_patch(Rectangle((76.5, y), 22, 12.0, fc=W_, ec=K, lw=LW_B))
    ax.add_patch(Rectangle((76.5, y + 9.0), 5.2, 3.0, fc=K, ec=K, lw=LW_B))
    ax.text(79.1, y + 10.5, f"RQ{n}", fontsize=S, weight="bold", color=W_, ha="center", va="center")
    if len(subs) == 3:
        ax.text(77.4, y + 7.4, t, fontsize=S, weight="bold", color=K, va="center")
        for j, s in enumerate(subs):
            ax.text(77.4, y + 5.3 - j * 2.0, s, fontsize=S, color=K, va="center")
    else:
        ax.text(77.4, y + 6.8, t, fontsize=S, weight="bold", color=K, va="center")
        for j, s in enumerate(subs):
            ax.text(77.4, y + 4.3 - j * 2.4, s, fontsize=S, color=K, va="center")

C1, C2 = 36.5, 78.5
YB = 9.4
line([87.5, 87.5], [BOT, YB]); line([C1, 87.5], [YB, YB])
for xc in (C1, C2):
    arrow((xc, YB), (xc, 7.6))

ax.add_patch(Rectangle((0.5, 0.5), 99, 7.1, fc=W_, ec=K, lw=LW_P))
ax.add_patch(Rectangle((0.5, 0.5), 15, 7.1, fc=G1, ec=K, lw=LW_P))
ax.text(8, 4.05, "VALIDATION", fontsize=B, weight="bold", color=K, ha="center", va="center")
for xc, t, s in [(C1, "Human labels", "130 reports · consensus and video-based"), (C2, "Cross-benchmark", "RAGTruth (17,790 responses) · FaithBench (800 summaries)")]:
    ax.text(xc, 5.1, t, fontsize=B, weight="bold", color=K, ha="center", va="center")
    ax.text(xc, 2.7, s, fontsize=S, color=K, ha="center", va="center")
line([57.5, 57.5], [0.5, 7.6])

fig.savefig(pathlib.Path(__file__).with_name('fig_method.pdf'))
plt.close(fig)
