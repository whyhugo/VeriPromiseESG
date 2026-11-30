"""Three small panels for section 5 of the poster, from the batch 3 numbers in
research/output/batch3_runs.md (the same numbers as the paper):

  a  shared encoder vs factorized cascade, test overall Macro-F1 per seed
  b  downstream test errors split into gate (false N/A, false substantive)
     and content errors, means over the three-backbone ensembles
  c  RoBERTa seed 42 trained three times vs five seeds, and the change from
     threshold tuning with 95% paired bootstrap intervals

Writes poster_panel_{a,b,c}.{pdf,png} to research/paper/poster/.

usage: PYTHONDONTWRITEBYTECODE=1 uv run --no-project --with matplotlib \
           python research/scripts/59_poster_panels.py
"""
import os

import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "poster")
TEAL, TEAL_LIGHT, TEAL_PALE = "#1c6b66", "#5fa39d", "#b9dcd8"
GRAY, INK, MUTED = "#8a9191", "#1d2b2a", "#5b6766"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Noto Serif", "Source Serif Pro", "DejaVu Serif"],
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "svg.fonttype": "none", "pdf.fonttype": 42,
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, "poster_panel_%s.%s" % (name, ext)),
                    dpi=300, bbox_inches="tight", transparent=ext == "pdf")
    plt.close(fig)


def panel_a():
    seeds = [42, 13, 77, 101, 202]
    rows = [("Shared encoder", [0.6515, 0.6483, 0.6523, 0.6443, 0.6481], "95.6%", GRAY),
            ("Factorized cascade", [0.6431, 0.6556, 0.6616, 0.6470, 0.6381], "100%", TEAL)]
    fig, ax = plt.subplots(figsize=(4.2, 1.9))
    for y, (name, vals, scr, color) in zip([1, 0], rows):
        mean = sum(vals) / len(vals)
        ax.scatter(vals, [y] * len(vals), s=46, color=color, alpha=0.75, zorder=3,
                   edgecolor="white", linewidth=0.8)
        ax.plot([mean, mean], [y - 0.22, y + 0.22], color=color, lw=2.4, zorder=4)
        ax.text(0.6680, y, "%.4f\n%s consistent" % (mean, scr), va="center",
                fontsize=9.5, color=color, linespacing=1.3)
    ax.set_yticks([1, 0], [r[0] for r in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(0.6350, 0.6660)
    ax.set_xticks([0.64, 0.65, 0.66])
    ax.set_xlabel("Test overall Macro-F1 (5 seeds; bar = mean)", fontsize=9.5, color=MUTED)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "a")


def panel_b():
    # gate edge, false N/A, false substantive, content (means over 3 seeds)
    rows = [("Evidence status", 62, 151, 187),
            ("Evidence quality", 107, 265, 174),
            ("Verification timeline", 59, 150, 493)]
    parts = [("False N/A", TEAL), ("False substantive", TEAL_LIGHT),
             ("Wrong class", TEAL_PALE)]
    fig, ax = plt.subplots(figsize=(4.2, 2.1))
    for y, (name, *vals) in zip([2, 1, 0], rows):
        left = 0
        for v, (_, color) in zip(vals, parts):
            ax.barh(y, v, left=left, height=0.58, color=color, edgecolor="white", lw=1)
            if v >= 50:
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=9,
                        color="white" if color != TEAL_PALE else INK)
            left += v
        gate = (vals[0] + vals[1]) / left
        ax.text(left + 12, y, "%d%% gate" % round(100 * gate), va="center",
                fontsize=9.5, color=TEAL)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.set_xlim(0, 800)
    ax.set_xlabel("Test errors (mean of 3 seeds)", fontsize=9.5, color=MUTED)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts],
              [n for n, _ in parts], ncol=3, frameon=False, fontsize=8.5,
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1,
              columnspacing=1)
    save(fig, "b")


def panel_c():
    fig, (top, bot) = plt.subplots(2, 1, figsize=(4.2, 3.2),
                                   gridspec_kw={"height_ratios": [1, 1.5], "hspace": 0.9})
    rows = [("Seed 42, 3 trainings", [0.6515, 0.6528, 0.6446], TEAL),
            ("5 different seeds", [0.6515, 0.6483, 0.6523, 0.6443, 0.6481], GRAY)]
    for y, (name, vals, color) in zip([1, 0], rows):
        ax_min, ax_max = min(vals), max(vals)
        top.plot([ax_min, ax_max], [y, y], color=color, lw=1.2, alpha=0.6)
        top.scatter(vals, [y] * len(vals), s=40, color=color, alpha=0.8, zorder=3,
                    edgecolor="white", linewidth=0.8)
        top.text(0.6545, y, "range %.4f" % (ax_max - ax_min), va="center",
                 fontsize=9, color=color)
    top.set_yticks([1, 0], [r[0] for r in rows])
    top.set_ylim(-0.6, 1.6)
    top.set_xlim(0.6430, 0.6590)
    top.set_xticks([0.645, 0.650, 0.655])
    top.set_title("RoBERTa test overall Macro-F1", fontsize=9.5, color=MUTED, loc="left")
    top.spines["left"].set_visible(False)
    top.tick_params(axis="y", length=0)

    tune = [("3 backbones", 0.0024, -0.0028, 0.0080),
            ("RoBERTa", -0.0098, -0.0159, -0.0035),
            ("MacBERT", -0.0088, -0.0145, -0.0028),
            ("DeBERTa", -0.0090, -0.0148, -0.0028)]
    for y, (name, d, lo, hi) in zip(range(len(tune) - 1, -1, -1), tune):
        color = GRAY if lo < 0 < hi else TEAL
        bot.plot([lo, hi], [y, y], color=color, lw=1.8)
        bot.scatter([d], [y], s=36, color=color, zorder=3)
        bot.text(0.0125, y, ("%+.4f" % d).replace("-", "−"), va="center", fontsize=9, color=color)
    bot.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    bot.set_yticks(range(len(tune) - 1, -1, -1), [t[0] for t in tune])
    bot.set_xlim(-0.020, 0.0125)
    bot.set_xticks([-0.015, -0.010, -0.005, 0, 0.005, 0.010],
                   ["−0.015", "", "−0.005", "0", "+0.005", ""])
    bot.set_ylim(-0.6, len(tune) - 0.4)
    bot.set_title("Threshold tuning: change on test (95% CI)", fontsize=9.5,
                  color=MUTED, loc="left")
    bot.spines["left"].set_visible(False)
    bot.tick_params(axis="y", length=0)
    save(fig, "c")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    panel_a()
    panel_b()
    panel_c()
