"""
Real accept/reject composition of each pipeline-score bin on the non-stratified
ICLR 2026 subset, for the README and paper.

  python figures/accept_rate_bars.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#FCFCFB"
TEXT_1 = "#0B0B0B"
TEXT_2 = "#52514E"
GRID = "#E4E3DE"
ACCEPT = "#2A78D6"
REJECT = "#EB6834"

GAP = 0.008
BAR_W = 0.62

RUNS = [
    ("claude.csv", "Claude Sonnet 4.6"),
    ("deepseek-v4.1-flash.csv", "DeepSeek-V4.1-Flash"),
]

BIN_DEFS = [
    ("≤3", lambda s: s < 3.0),
    ("3–4", lambda s: (s >= 3.0) & (s < 4.0)),
    ("4–5", lambda s: (s >= 4.0) & (s < 5.0)),
    ("5–6", lambda s: (s >= 5.0) & (s < 6.0)),
    ("6–7", lambda s: (s >= 6.0) & (s < 7.0)),
    ("≥7", lambda s: s >= 7.0),
]

root = Path(__file__).resolve().parent.parent
non_strat_ids = {
    line.strip()
    for line in (root / "results" / "iclr2026_non_strat_ids.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
}

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.95), sharex=True, sharey=True)
fig.patch.set_facecolor(SURFACE)

handles = {}
for ax, (fname, title) in zip(axes, RUNS):
    seen = set()
    pred, accepted = [], []
    with open(root / "results" / fname, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["paper_id"].strip()
            if pid not in non_strat_ids or pid in seen:
                continue
            if row["gt_binary"].strip() not in ("Accept", "Reject"):
                continue
            try:
                p_val = float(row["pred_score"])
            except (TypeError, ValueError):
                continue
            if not (0.0 <= p_val <= 10.0):
                continue
            seen.add(pid)
            pred.append(p_val)
            accepted.append(row["gt_binary"].strip() == "Accept")
    pred = np.array(pred)
    accepted = np.array(accepted)

    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, linestyle="solid")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)

    for i, (_, mask_fn) in enumerate(BIN_DEFS):
        mask = mask_fn(pred)
        if not mask.any():
            continue
        share = accepted[mask].mean()
        if share > 0:
            handles["accepted"] = ax.bar(i, share, width=BAR_W, color=ACCEPT, linewidth=0)
        if share < 1:
            bottom = share + GAP if share > 0 else 0.0
            handles["rejected"] = ax.bar(i, 1 - bottom, bottom=bottom, width=BAR_W,
                                         color=REJECT, linewidth=0)

    ax.set_xticks(range(len(BIN_DEFS)))
    ax.set_xticklabels([lbl for lbl, _ in BIN_DEFS])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(colors=TEXT_2, labelsize=7.5, length=3, width=0.8)

    ax.set_title(title, fontsize=9.0, color=TEXT_1, fontweight="bold", pad=7)
    ax.set_xlabel("pipeline score", fontsize=8.0, color=TEXT_2)

axes[0].set_ylabel("share of papers by real outcome", fontsize=8.0, color=TEXT_2)

order = ["accepted", "rejected"]
fig.legend([handles[k] for k in order], order, loc="lower center", ncol=2,
           frameon=False, fontsize=7.6, labelcolor=TEXT_2,
           handletextpad=0.6, columnspacing=2.2, bbox_to_anchor=(0.5, 0.01))

fig.subplots_adjust(left=0.095, right=0.985, top=0.90, bottom=0.22, wspace=0.08)

out = Path(__file__).resolve().parent
fig.savefig(out / "accept_rate_bars.pdf", facecolor=SURFACE)
fig.savefig(out / "accept_rate_bars.png", dpi=200, facecolor=SURFACE)
print(f"wrote {out/'accept_rate_bars.pdf'} and {out/'accept_rate_bars.png'}")
