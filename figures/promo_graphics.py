# %% Imports, paths, and dark-observatory design palette
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent
XHS_DIR = OUT_DIR / "xhs"
XHS_DIR.mkdir(parents=True, exist_ok=True)

# Noto Sans CJK SC covers both crisp Latin and Simplified Chinese without missing-glyph warnings
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Ubuntu", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG = "#090E1A"
PANEL = "#111827"
PANEL_ALT = "#162033"
LINE = "#24324B"
LINE_SOFT = "#1C283D"
TXT_1 = "#F8FAFC"
TXT_2 = "#94A3B8"
TXT_3 = "#64748B"

CYAN = "#38BDF8"
CYAN_BG = "#0C2D48"
BLUE = "#60A5FA"
ORANGE = "#FB923C"
EMERALD = "#34D399"
EMERALD_BG = "#063729"
TEAL = "#2DD4BF"
TEAL_BG = "#0A3333"
ROSE = "#FB7185"
ROSE_BG = "#45121F"
AMBER = "#FBBF24"
AMBER_BG = "#3F2B08"
TRACK = "#1E293B"

WALL_PAPERS = [
    ("SzXDuBN8M1", "TD-JEPA: Latent-predictive Representations for Zero-Shot RL"),
    ("yjrVOxjkDR", "Persona Features Control Emergent Misalignment"),
    ("UJ2UUjT2ko", "Mixing Mechanisms: How LMs Retrieve Bound Entities In-Context"),
    ("nHrYBGujps", "BIRD-INTERACT: Dynamic Text-to-SQL Evaluation"),
    ("FMjeC9Msws", "The Art of Scaling Reinforcement Learning Compute for LLMs"),
    ("ck0aZTAnwK", "Pre-training under Infinite Compute"),
    ("Gk7gLAtVDO", "Is it Thinking or Cheating? Detecting Implicit Reward Hacking"),
    ("FtL9eEmU6v", "EditBench: Real-World Instructed Code Edits"),
    ("Vsgq2ldr4K", "Reasoning with Sampling: Base Models Are Smarter Than You Think"),
    ("txiGUfI4yF", "Latent Stochastic Interpolants"),
    ("ey7CXUBn1g", "AdaSVD: Adaptive SVD for Large Language Models"),
    ("bxZUPQbvp0", "EconAgentBench: Economic Benchmarks for LLM Agents"),
    ("WhO6Km5Rku", "QubitCache: Quantum-Inspired KV-Cache Compression"),
    ("5o0zF03RP9", "IncentRL: Bayesian Adaptation of Preference Gaps in RL"),
    ("TjF9WLcu8o", "Contrastive-Online-Meta (COM) for Instruction-Tuned CodeLLMs"),
    ("r5Ii1GTEWj", "Motion-R1: Latent-Intent Motion Generation with Physics"),
]

CASE_HIGH = {
    "paper_id": "SzXDuBN8M1",
    "tag": "CASE 01 · HIGH-CONFIDENCE ORAL",
    "title": "TD-JEPA: Latent-predictive Representations for Zero-Shot RL",
    "accent": EMERALD,
    "accent_bg": EMERALD_BG,
    "audit_lines": [
        "CRITIC  -> Flagged ablation confounding on multi-step TD attribution.",
        "MERGER  -> Verified Eq. 5-9 & ~65 tasks across ExoRL/DMC + OGBench.",
        "ANCHORS -> Ranked above 5-6 RL cluster; matched 7.0 accepts (i8LCUpKvAz).",
    ],
    "zh_note": "核查后确认离线多步 TD 目标与约 65 个零样本 RL 任务成立，\n仅在主消融归因有轻微瑕疵，锚点定位在 7.0 高分区。",
}

CASE_LOW = {
    "paper_id": "TjF9WLcu8o",
    "tag": "CASE 02 · CLEAR STRUCTURAL REJECT",
    "title": "Contrastive-Online-Meta (COM) for Instruction-Tuned CodeLLMs",
    "accent": ROSE,
    "accent_bg": ROSE_BG,
    "audit_lines": [
        "CRITIC  -> Flagged headline 12-18% gains with no experiment tables.",
        "MERGER  -> Verified zero empirical measurements; Eqs. 4-6 invert loss.",
        "ANCHORS -> Placed below 2.5-3.5 anchors that report real experiments.",
    ],
    "zh_note": "逐段查证发现宣称的 12-18% 提升全篇无任何实验数据，\n且公式 4-6 与宣称目标相反，锚点定位在 1.5 极低分区。",
}


# %% Mechanical leaf helpers for loading CSVs and drawing dark UI primitives
def load_csv_rows(path: Path) -> list[dict]:
    """Read valid [0, 10] scored rows with binary Accept/Reject labels."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gt_bin = r["gt_binary"].strip()
            if gt_bin not in ("Accept", "Reject"):
                continue
            try:
                pred = float(r["pred_score"])
                gt_avg = float(r["gt_avg_score"])
            except (TypeError, ValueError):
                continue
            if not (0.0 <= pred <= 10.0):
                continue
            indiv = []
            for k in range(7):
                val = r.get(f"gt_score_{k}", "")
                if val not in ("", None):
                    try:
                        indiv.append(int(round(float(val))))
                    except ValueError:
                        pass
            rows.append({
                "paper_id": r["paper_id"].strip(),
                "pred_score": pred,
                "gt_avg_score": gt_avg,
                "gt_decision": r["gt_decision"].strip(),
                "gt_binary": gt_bin,
                "y": 1.0 if gt_bin == "Accept" else 0.0,
                "indiv_scores": indiv,
            })
    return rows


def draw_panel(ax, x, y, w, h, fc=PANEL, ec=LINE, lw=1.0, r=0.016, zorder=1):
    """Draw a rounded dark panel in axes coordinates."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_tag(ax, x, y, text, fc, tc, fontsize=7.8, ha="left", va="center", mono=False, pad=0.30, zorder=5):
    """Draw a crisp dark-surface status pill."""
    kwargs = {"family": "DejaVu Sans Mono"} if mono else {}
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha=ha,
        va=va,
        fontsize=fontsize,
        fontweight="bold",
        color=tc,
        bbox=dict(boxstyle=f"round,pad={pad}", facecolor=fc, edgecolor=tc, linewidth=0.7),
        zorder=zorder,
        **kwargs,
    )


def outcome_meta(gt_decision: str) -> tuple[str, str, str]:
    """Map ICLR decision string to compact uppercase label, dark bg tint, and accent color."""
    if "Oral" in gt_decision:
        return "ORAL", EMERALD_BG, EMERALD
    if "Accept" in gt_decision:
        return "POSTER", TEAL_BG, TEAL
    if "Withdrawn" in gt_decision:
        return "WITHDRAWN", AMBER_BG, AMBER
    return "REJECT", ROSE_BG, ROSE


# %% Load reference runs and fit exact MLE logistic P(Accept | score)
ds_cal_rows = load_csv_rows(RESULTS_DIR / "deepseek-v4.1-flash_iclr2026_test400_x4.csv")
ds_all_rows = load_csv_rows(RESULTS_DIR / "deepseek-v4.1-flash.csv")
qwen_all_rows = load_csv_rows(RESULTS_DIR / "qwen4-35b-a3b.csv")
claude_rows = load_csv_rows(RESULTS_DIR / "claude.csv")

train_pids = {r["paper_id"] for r in ds_cal_rows}
seen = set()
ds_test_rows = []
for r in ds_all_rows:
    if r["paper_id"] in train_pids or r["paper_id"] in seen:
        continue
    seen.add(r["paper_id"])
    ds_test_rows.append(r)
assert len(ds_test_rows) == 379, f"Expected 379 held-out rows, got {len(ds_test_rows)}"
ds_by_id = {r["paper_id"]: r for r in ds_test_rows}

# Exact MLE logistic fit via Newton-Raphson on non-stratified test400_x4
x_tr = np.array([r["pred_score"] for r in ds_cal_rows], dtype=np.float64)
y_tr = np.array([r["y"] for r in ds_cal_rows], dtype=np.float64)
platt_a, platt_b = 1.0, -5.0
for _ in range(50):
    z = np.clip(platt_a * x_tr + platt_b, -60.0, 60.0)
    p = 1.0 / (1.0 + np.exp(-z))
    w = np.maximum(p * (1.0 - p), 1e-12)
    g0 = float(np.sum((p - y_tr) * x_tr))
    g1 = float(np.sum(p - y_tr))
    h00 = float(np.sum(w * x_tr * x_tr))
    h01 = float(np.sum(w * x_tr))
    h11 = float(np.sum(w))
    det = h00 * h11 - h01 * h01
    da = (h11 * g0 - h01 * g1) / det
    db = (-h01 * g0 + h00 * g1) / det
    platt_a -= da
    platt_b -= db
    if abs(da) < 1e-10 and abs(db) < 1e-10:
        break

x_te = np.array([r["pred_score"] for r in ds_test_rows], dtype=np.float64)
y_te = np.array([r["y"] for r in ds_test_rows], dtype=np.float64)
p_te = 1.0 / (1.0 + np.exp(-np.clip(platt_a * x_te + platt_b, -60.0, 60.0)))

# Merged score bins (<=3.0 and >=7.0)
x_te_bin = np.round(x_te * 2.0) / 2.0
bin_specs = [
    ("≤3.0", x_te_bin <= 3.0),
    ("3.5", x_te_bin == 3.5),
    ("4.0", x_te_bin == 4.0),
    ("4.5", x_te_bin == 4.5),
    ("5.0", x_te_bin == 5.0),
    ("5.5", x_te_bin == 5.5),
    ("6.0", x_te_bin == 6.0),
    ("6.5", x_te_bin == 6.5),
    ("≥7.0", x_te_bin >= 7.0),
]
bin_labels, bin_pred_p, bin_true_p = [], [], []
for lbl, mask in bin_specs:
    if np.any(mask):
        bin_labels.append(lbl)
        bin_pred_p.append(float(np.mean(p_te[mask])) * 100.0)
        bin_true_p.append(float(np.mean(y_te[mask])) * 100.0)

# Multi-model Pearson r vs mean human reviewer score
def pearson_of(rows: list[dict]) -> float:
    return float(np.corrcoef([r["pred_score"] for r in rows], [r["gt_avg_score"] for r in rows])[0, 1])

r_claude = pearson_of(claude_rows)
r_qwen = pearson_of(qwen_all_rows)
r_ds41 = pearson_of(ds_all_rows)


# %% 1. README Hero Observatory Banner (figures/hero_summary.png)
fig = plt.figure(figsize=(14.5, 5.4), dpi=220, facecolor=BG)
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)
bg.axis("off")

# Left column: Wordmark + 3 stacked KPI telemetry cards
draw_panel(bg, 0.018, 0.045, 0.330, 0.910, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.040, 0.898, "TWO-STAGE AGENTIC PEER REVIEW", fontsize=8.0, fontweight="bold", color=CYAN, family="DejaVu Sans Mono")
bg.text(0.040, 0.822, "ARD-Review", fontsize=26.0, fontweight="bold", color=TXT_1, va="center")
bg.text(0.040, 0.735, "Harsh Critic -> Verification Merger\n10,000+ Human-Review Anchor RAG\nOut-of-Sample Logistic Calibration", fontsize=9.0, color=TXT_2, va="top", linespacing=1.45)

kpis = [
    ("80.1%", "BLIND PAIRWISE WIN RATE", "vs. Direct, DeepReviewer & CSPaper", EMERALD, 0.445),
    ("0.718", "PEAK HUMAN SCORE PEARSON r", "Opus 4.6 (0.718) · Sonnet 4.6 (0.700)", ORANGE, 0.265),
    ("0.811", "PEAK ACCEPTANCE AUROC", "Opus 4.6 (0.811) · vs. Human (0.810)", CYAN, 0.085),
]
for val, k_title, k_sub, acc_col, ky in kpis:
    draw_panel(bg, 0.036, ky, 0.294, 0.148, fc=PANEL_ALT, ec=LINE_SOFT, lw=0.9, r=0.014, zorder=2)
    draw_panel(bg, 0.036, ky + 0.016, 0.006, 0.116, fc=acc_col, ec="none", lw=0, r=0.003, zorder=3)
    bg.text(0.056, ky + 0.074, val, fontsize=19.5, fontweight="bold", color=acc_col, va="center", zorder=4)
    bg.text(0.145, ky + 0.098, k_title, fontsize=7.6, fontweight="bold", color=TXT_1, va="center", zorder=4)
    bg.text(0.145, ky + 0.046, k_sub, fontsize=7.1, color=TXT_2, va="center", zorder=4)

# Right top stage: Calibration Bar Comparison (Observed vs Logistic Predicted)
draw_panel(bg, 0.366, 0.435, 0.616, 0.520, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.386, 0.908, "HELD-OUT ICLR 2026 ACCEPTANCE CALIBRATION  ·  DEEPSEEK-V4.1-FLASH", fontsize=8.8, fontweight="bold", color=TXT_1, family="DejaVu Sans Mono")
draw_tag(bg, 0.964, 0.908, "2-PARAM LOGISTIC", CYAN_BG, CYAN, fontsize=7.5, ha="right", mono=True, pad=0.25)

ax_cal = fig.add_axes([0.415, 0.505, 0.545, 0.345])
ax_cal.set_facecolor(PANEL)
xp = np.arange(len(bin_labels), dtype=np.float64)
ax_cal.bar(xp - 0.18, bin_true_p, width=0.34, color=ORANGE, edgecolor="none", label="Observed Accept Rate", zorder=3)
ax_cal.bar(xp + 0.18, bin_pred_p, width=0.34, color=CYAN, edgecolor="none", label="Predicted P(Accept)", zorder=3)
ax_cal.set_xticks(xp)
ax_cal.set_xticklabels(bin_labels, fontsize=8.8, color=TXT_1, fontweight="bold")
ax_cal.set_ylim(0, 102)
ax_cal.set_yticks([0, 25, 50, 75, 100])
ax_cal.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0, color=TXT_2)
ax_cal.grid(True, axis="y", color=LINE_SOFT, lw=0.8, zorder=0)
ax_cal.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=TXT_1, ncol=2)
for side in ("top", "right"):
    ax_cal.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax_cal.spines[side].set_color(LINE)
ax_cal.tick_params(colors=TXT_2, length=3)

# Right bottom left: Multi-Model Score Alignment (exact paper Table 2 & Table 5 + Qwen4-35B)
draw_panel(bg, 0.366, 0.045, 0.298, 0.360, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.384, 0.362, "SCORE ALIGNMENT (PEARSON r)", fontsize=8.0, fontweight="bold", color=TXT_1, family="DejaVu Sans Mono")
bg.text(0.648, 0.362, "┄ Human 0.603", fontsize=7.0, fontweight="bold", color=ORANGE, ha="right", va="center")
ax_m = fig.add_axes([0.464, 0.085, 0.182, 0.238])
ax_m.set_facecolor(PANEL)
m_lbls = ["DeepSeek-V4.1", "Qwen4-35B", "Sonnet 4.6", "Opus 4.6"]
m_vals = [0.595, r_qwen, 0.700, 0.718]
m_cols = [CYAN, BLUE, TEAL, EMERALD]
ax_m.axvline(0.6025, color=ORANGE, linestyle="--", lw=1.1, zorder=4)
ax_m.barh(range(4), m_vals, height=0.55, color=m_cols, zorder=3)
for i, v in enumerate(m_vals):
    ax_m.text(v + 0.018, i, f"{v:.3f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=TXT_1)
ax_m.set_yticks(range(4))
ax_m.set_yticklabels(m_lbls, fontsize=7.6, color=TXT_2, fontweight="bold")
ax_m.set_xlim(0, 0.88)
ax_m.set_xticks([])
for side in ("top", "right", "bottom"):
    ax_m.spines[side].set_visible(False)
ax_m.spines["left"].set_color(LINE)
ax_m.tick_params(length=0, pad=5)

# Right bottom right: Head-to-Head Blind Win Rate
draw_panel(bg, 0.680, 0.045, 0.302, 0.360, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.698, 0.362, "BLIND JUDGE WIN RATE", fontsize=8.2, fontweight="bold", color=TXT_1, family="DejaVu Sans Mono")
ax_w = fig.add_axes([0.785, 0.088, 0.178, 0.230])
ax_w.set_facecolor(PANEL)
w_lbls = ["CSPaper", "DeepReviewer v2", "Direct Review", "DeepReviewer 14B"]
w_vals = [52.2, 75.3, 94.1, 98.7]
w_cols = [TXT_3, BLUE, CYAN, EMERALD]
ax_w.axvline(50.0, color=LINE, linestyle="--", lw=1.0, zorder=1)
ax_w.barh(range(4), w_vals, height=0.56, color=w_cols, zorder=3)
for i, v in enumerate(w_vals):
    ax_w.text(v + 2.0, i, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color=TXT_1)
ax_w.set_yticks(range(4))
ax_w.set_yticklabels(w_lbls, fontsize=7.6, color=TXT_2, fontweight="bold")
ax_w.set_xlim(0, 122)
ax_w.set_xticks([])
for side in ("top", "right", "bottom"):
    ax_w.spines[side].set_visible(False)
ax_w.spines["left"].set_color(LINE)
ax_w.tick_params(length=0, pad=5)

fig.savefig(OUT_DIR / "hero_summary.png", dpi=220, facecolor=BG)
plt.close(fig)


# %% 2. Horizontal Split Audit Dossiers (figures/high_low_showcase.png)
fig_hl = plt.figure(figsize=(14.5, 7.6), dpi=220, facecolor=BG)
bg_hl = fig_hl.add_axes([0, 0, 1, 1])
bg_hl.set_xlim(0, 1)
bg_hl.set_ylim(0, 1)
bg_hl.axis("off")

bg_hl.text(0.022, 0.955, "ICLR 2026 HELD-OUT AUDIT DOSSIERS", fontsize=14.5, fontweight="bold", color=TXT_1, va="center")
bg_hl.text(0.978, 0.955, "DeepSeek-V4.1-Flash  ·  Zero overlap with calibration split  ·  Real OpenReview scores & outcomes", fontsize=8.8, color=TXT_2, ha="right", va="center")

rng_dist = np.random.default_rng(7)
jitter_y = rng_dist.uniform(-0.34, 0.34, size=len(x_te))
jitter_x = rng_dist.uniform(-0.14, 0.14, size=len(x_te))

for idx_c, (spec, y_bot) in enumerate([(CASE_HIGH, 0.495), (CASE_LOW, 0.045)]):
    row = ds_by_id[spec["paper_id"]]
    p_acc = float(1.0 / (1.0 + np.exp(-np.clip(platt_a * row["pred_score"] + platt_b, -60.0, 60.0)))) * 100.0
    out_lbl, out_bg, out_tc = outcome_meta(row["gt_decision"])
    scores_str = ", ".join(str(v) for v in row["indiv_scores"])
    h_strip = 0.415

    draw_panel(bg_hl, 0.020, y_bot, 0.960, h_strip, fc=PANEL, ec=LINE, lw=1.1, r=0.018)
    draw_panel(bg_hl, 0.020, y_bot + 0.025, 0.006, h_strip - 0.050, fc=spec["accent"], ec="none", lw=0, r=0.003, zorder=3)

    # Top row inside dossier: tag + OpenReview ID + real outcome tag
    bg_hl.text(0.042, y_bot + h_strip - 0.038, f"{spec['tag']}   |   OpenReview {row['paper_id']}", fontsize=8.2, fontweight="bold", color=spec["accent"], family="DejaVu Sans Mono", va="center")
    draw_tag(bg_hl, 0.960, y_bot + h_strip - 0.038, f"ACTUAL ICLR 2026: {out_lbl}  (Human {row['gt_avg_score']:.2f} [{scores_str}])", out_bg, out_tc, fontsize=7.8, ha="right", mono=True, pad=0.28)

    # Paper title across full width
    bg_hl.text(0.042, y_bot + h_strip - 0.088, spec["title"], fontsize=13.0, fontweight="bold", color=TXT_1, va="center")
    bg_hl.plot([0.042, 0.960], [y_bot + h_strip - 0.125, y_bot + h_strip - 0.125], color=LINE_SOFT, lw=0.9)

    # Zone 1 (Left): Calibrated P(Accept) + progress track + AI vs Human
    bg_hl.text(0.042, y_bot + 0.252, "CALIBRATED P(ACCEPT)", fontsize=7.5, fontweight="bold", color=TXT_3, family="DejaVu Sans Mono")
    bg_hl.text(0.042, y_bot + 0.165, f"{p_acc:.1f}%", fontsize=30.0, fontweight="bold", color=spec["accent"], va="center")
    # Glowing progress bar
    draw_panel(bg_hl, 0.042, y_bot + 0.102, 0.195, 0.018, fc=TRACK, ec="none", lw=0, r=0.007, zorder=2)
    draw_panel(bg_hl, 0.042, y_bot + 0.102, max(0.012, 0.195 * (p_acc / 100.0)), 0.018, fc=spec["accent"], ec="none", lw=0, r=0.007, zorder=3)
    bg_hl.text(0.042, y_bot + 0.058, f"AI Score: {row['pred_score']:.1f} / 10   ·   Human Avg: {row['gt_avg_score']:.2f}", fontsize=8.4, fontweight="bold", color=TXT_1)
    bg_hl.text(0.042, y_bot + 0.026, "Base venue acceptance rate ~40%", fontsize=7.5, color=TXT_3)

    # Zone 2 (Middle): Real 379-paper ICLR 2026 distribution strip with highlighted crosshair
    bg_hl.text(0.268, y_bot + 0.252, "POSITION IN HELD-OUT ICLR 2026 POOL", fontsize=7.5, fontweight="bold", color=TXT_3, family="DejaVu Sans Mono")
    ax_d = fig_hl.add_axes([0.268, y_bot + 0.055, 0.295, 0.175])
    ax_d.set_facecolor(PANEL_ALT)
    acc_mask = y_te == 1.0
    ax_d.scatter(x_te[~acc_mask] + jitter_x[~acc_mask], jitter_y[~acc_mask] - 0.45, s=11, color=ROSE, alpha=0.38, linewidths=0, label="Reject")
    ax_d.scatter(x_te[acc_mask] + jitter_x[acc_mask], jitter_y[acc_mask] + 0.45, s=11, color=EMERALD, alpha=0.45, linewidths=0, label="Accept")
    ax_d.axvline(row["pred_score"], color=spec["accent"], lw=2.2, zorder=4)
    y_pin = 0.45 if row["y"] == 1.0 else -0.45
    ax_d.scatter([row["pred_score"]], [y_pin], s=115, facecolor=spec["accent"], edgecolor=TXT_1, lw=1.6, zorder=5)
    ax_d.set_xlim(0.4, 7.8)
    ax_d.set_ylim(-1.05, 1.05)
    ax_d.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax_d.set_yticks([-0.45, 0.45])
    ax_d.set_yticklabels(["Reject", "Accept"], fontsize=7.5, color=TXT_2, fontweight="bold")
    ax_d.set_xlabel("DeepSeek-V4.1-Flash Score", fontsize=7.5, color=TXT_2)
    ax_d.tick_params(axis="x", labelsize=7.5, colors=TXT_2)
    for side in ("top", "right"):
        ax_d.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_d.spines[side].set_color(LINE)

    # Zone 3 (Right): Two-Stage Agent Audit Log
    bg_hl.text(0.592, y_bot + 0.252, "TWO-STAGE VERIFICATION & ANCHOR LOG", fontsize=7.5, fontweight="bold", color=TXT_3, family="DejaVu Sans Mono")
    draw_panel(bg_hl, 0.592, y_bot + 0.032, 0.368, 0.205, fc="#0B1220", ec=LINE_SOFT, lw=0.9, r=0.012, zorder=2)
    cy = y_bot + 0.212
    for line in spec["audit_lines"]:
        prefix, rest = line.split("->", 1)
        wrapped = "\n".join(textwrap.wrap(rest.strip(), width=43)[:2])
        bg_hl.text(0.606, cy, prefix.strip(), fontsize=7.4, fontweight="bold", color=spec["accent"], family="DejaVu Sans Mono", va="top", zorder=3)
        bg_hl.text(0.672, cy, wrapped, fontsize=7.8, color=TXT_1, va="top", linespacing=1.28, zorder=3)
        cy -= 0.064

fig_hl.savefig(OUT_DIR / "high_low_showcase.png", dpi=220, facecolor=BG)
plt.close(fig_hl)


# %% 3. Dark Obsidian 4x4 Evaluation Matrix Wall (README + Xiaohongshu Portrait)
def render_dark_wall(out_path: Path, figsize: tuple[float, float], dpi: int, vertical: bool = False):
    fig_w = plt.figure(figsize=figsize, dpi=dpi, facecolor=BG)
    ax = fig_w.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if vertical:
        ax.text(0.032, 0.964, "ICLR 2026 样本外 4×4 实测墙", fontsize=17.5, fontweight="bold", color=TXT_1, va="center")
        ax.text(0.032, 0.935, "ARD-Review (DeepSeek-V4.1-Flash) 预测录取率 vs. 真实人类均分与结果", fontsize=9.2, color=TXT_2, va="center")
    else:
        ax.text(0.022, 0.962, "ICLR 2026 HELD-OUT PREDICTION MATRIX (4×4)", fontsize=14.8, fontweight="bold", color=TXT_1, va="center")
        ax.text(0.022, 0.934, "DeepSeek-V4.1-Flash calibrated P(Accept) & AI score vs. real ICLR 2026 reviewer avg & outcome", fontsize=9.0, color=TXT_2, va="center")
        draw_tag(ax, 0.978, 0.962, "REJECT", ROSE_BG, ROSE, fontsize=7.4, ha="right", mono=True, pad=0.24)
        draw_tag(ax, 0.922, 0.962, "WITHDRAWN", AMBER_BG, AMBER, fontsize=7.4, ha="right", mono=True, pad=0.24)
        draw_tag(ax, 0.840, 0.962, "POSTER", TEAL_BG, TEAL, fontsize=7.4, ha="right", mono=True, pad=0.24)
        draw_tag(ax, 0.778, 0.962, "ORAL", EMERALD_BG, EMERALD, fontsize=7.4, ha="right", mono=True, pad=0.24)

    left, right = (0.032, 0.968) if vertical else (0.022, 0.978)
    top, bottom = 0.902, 0.048
    gap_x = 0.014
    gap_y = 0.016
    cw = (right - left - 3 * gap_x) / 4.0
    ch = (top - bottom - 3 * gap_y) / 4.0

    for idx, (pid, short_title) in enumerate(WALL_PAPERS):
        row = ds_by_id[pid]
        r_idx, c_idx = idx // 4, idx % 4
        x0 = left + c_idx * (cw + gap_x)
        y0 = top - (r_idx + 1) * ch - r_idx * gap_y

        p_acc = float(1.0 / (1.0 + np.exp(-np.clip(platt_a * row["pred_score"] + platt_b, -60.0, 60.0)))) * 100.0
        out_lbl, out_bg, out_tc = outcome_meta(row["gt_decision"])
        bar_col = EMERALD if p_acc >= 65.0 else (CYAN if p_acc >= 45.0 else ROSE)

        draw_panel(ax, x0, y0, cw, ch, fc=PANEL, ec=LINE, lw=1.0, r=0.013, zorder=1)

        # Header: OpenReview ID + real outcome tag
        ax.text(x0 + 0.011, y0 + ch - 0.024, pid, fontsize=6.9 if not vertical else 6.4, color=TXT_3, family="DejaVu Sans Mono", va="center", zorder=3)
        draw_tag(ax, x0 + cw - 0.010, y0 + ch - 0.024, out_lbl, out_bg, out_tc, fontsize=6.4 if not vertical else 5.8, ha="right", mono=True, pad=0.20, zorder=3)

        # Crisp paper title
        wrap_w = 29 if not vertical else 22
        max_l = 3 if not vertical else 4
        t_lines = textwrap.wrap(short_title, width=wrap_w)[:max_l]
        ax.text(
            x0 + 0.011,
            y0 + ch - 0.046,
            "\n".join(t_lines),
            fontsize=8.2 if not vertical else 7.0,
            fontweight="bold",
            color=TXT_1,
            va="top",
            linespacing=1.22,
            zorder=3,
        )

        # Probability readout + horizontal progress track
        p_y = y0 + ch * 0.30
        ax.text(x0 + 0.011, p_y + 0.010, f"{p_acc:.1f}%", fontsize=15.0 if not vertical else 13.0, fontweight="bold", color=bar_col, va="bottom", zorder=3)
        ax.text(x0 + cw - 0.011, p_y + 0.014, "PRED P(ACC)", fontsize=5.9 if not vertical else 5.3, color=TXT_3, family="DejaVu Sans Mono", ha="right", va="bottom", zorder=3)
        track_w = cw - 0.022
        draw_panel(ax, x0 + 0.011, p_y - 0.008, track_w, 0.010, fc=TRACK, ec="none", lw=0, r=0.004, zorder=2)
        draw_panel(ax, x0 + 0.011, p_y - 0.008, max(0.008, track_w * (p_acc / 100.0)), 0.010, fc=bar_col, ec="none", lw=0, r=0.004, zorder=3)

        # Bottom dual score bar: AI vs Human
        ax.text(x0 + 0.011, y0 + 0.018, f"AI {row['pred_score']:.1f}", fontsize=7.6 if not vertical else 6.7, color=TXT_2, family="DejaVu Sans Mono", fontweight="bold", va="bottom", zorder=3)
        ax.text(x0 + cw - 0.011, y0 + 0.018, f"Human {row['gt_avg_score']:.2f}", fontsize=7.8 if not vertical else 6.8, color=TXT_1, family="DejaVu Sans Mono", fontweight="bold", ha="right", va="bottom", zorder=3)

    foot_l = "16 篇均为 ICLR 2026 去重样本外论文（含 Oral / Poster / Withdrawn / Reject 与边界样本）" if vertical else "All 16 submissions are held-out ICLR 2026 papers with zero calibration-split overlap (includes borderline cases)."
    ax.text(left, 0.020, foot_l, fontsize=7.8 if not vertical else 7.4, color=TXT_3, va="center")
    ax.text(right, 0.020, "github.com/weathon/ARD-Review", fontsize=8.0 if not vertical else 7.6, color=CYAN, fontweight="bold", family="DejaVu Sans Mono", ha="right", va="center")

    fig_w.savefig(out_path, dpi=dpi, facecolor=BG)
    plt.close(fig_w)


render_dark_wall(OUT_DIR / "iclr2026_wall_4x4.png", figsize=(15.0, 10.6), dpi=220, vertical=False)


# %% 4. Original Xiaohongshu 3:4 Vertical Posters (1200 x 1600 px @ 200 dpi)
# Poster 1: Bold Dark Tech Cover Poster
fig_x1 = plt.figure(figsize=(6.0, 8.0), dpi=200, facecolor=BG)
ax1 = fig_x1.add_axes([0, 0, 1, 1])
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis("off")

draw_tag(ax1, 0.06, 0.945, "OPEN-SOURCE AI REVIEWER", CYAN_BG, CYAN, fontsize=8.2, mono=True, pad=0.30)
ax1.text(0.94, 0.945, "ARD-Review", fontsize=11.0, fontweight="bold", color=TXT_2, family="DejaVu Sans Mono", ha="right", va="center")

ax1.text(0.06, 0.870, "开源 AI 审稿，到底准不准？", fontsize=22.0, fontweight="bold", color=TXT_1, va="center")
ax1.text(0.06, 0.812, "双阶段核查审稿 + 万篇真实论文锚点校准\nICLR 2026 样本外真实盲测成绩单", fontsize=10.5, color=TXT_2, va="top", linespacing=1.45)

# Three glowing KPI cards side-by-side (exact paper headline results)
kpi_boxes = [
    (0.06, "80.1%", "盲评对战胜率", "胜出率总计", EMERALD),
    (0.365, "0.718", "人类打分相关性", "Opus 4.6 r", ORANGE),
    (0.67, "0.811", "录取预测 AUC", "超越单人 0.810", CYAN),
]
for bx, bval, blbl, bsub, bcol in kpi_boxes:
    draw_panel(ax1, bx, 0.595, 0.270, 0.145, fc=PANEL, ec=LINE, lw=1.1, r=0.018)
    draw_panel(ax1, bx + 0.015, 0.728, 0.240, 0.008, fc=bcol, ec="none", lw=0, r=0.004, zorder=3)
    ax1.text(bx + 0.135, 0.678, bval, fontsize=20.0, fontweight="bold", color=bcol, ha="center", va="center")
    ax1.text(bx + 0.135, 0.635, blbl, fontsize=8.4, fontweight="bold", color=TXT_1, ha="center", va="center")
    ax1.text(bx + 0.135, 0.610, bsub, fontsize=7.2, color=TXT_3, ha="center", va="center")

# Main visual on cover: Observed vs Predicted Acceptance Rate by Score
draw_panel(ax1, 0.06, 0.135, 0.88, 0.425, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
ax1.text(0.09, 0.526, "ICLR 2026 样本外：预测录取率 vs. 真实录取率", fontsize=10.5, fontweight="bold", color=TXT_1, va="center")
ax1.text(0.09, 0.494, "DeepSeek-V4.1-Flash · 独立非分层集拟合 2 参数逻辑回归", fontsize=8.0, color=TXT_2, va="center")

sub_cov = fig_x1.add_axes([0.14, 0.205, 0.76, 0.255])
sub_cov.set_facecolor(PANEL)
xp = np.arange(len(bin_labels), dtype=np.float64)
sub_cov.bar(xp - 0.18, bin_true_p, width=0.35, color=ORANGE, edgecolor="none", label="真实录取率 (Ground Truth)", zorder=3)
sub_cov.bar(xp + 0.18, bin_pred_p, width=0.35, color=CYAN, edgecolor="none", label="模型预测 (Logistic)", zorder=3)
sub_cov.set_xticks(xp)
sub_cov.set_xticklabels(bin_labels, fontsize=8.2, color=TXT_1, fontweight="bold")
sub_cov.set_ylim(0, 102)
sub_cov.set_yticks([0, 25, 50, 75, 100])
sub_cov.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.8, color=TXT_2)
sub_cov.set_xlabel("AI 预测分数区间", fontsize=8.5, color=TXT_2)
sub_cov.grid(True, axis="y", color=LINE_SOFT, lw=0.8, zorder=0)
sub_cov.legend(loc="upper left", frameon=False, fontsize=8.0, labelcolor=TXT_1)
for side in ("top", "right"):
    sub_cov.spines[side].set_visible(False)
for side in ("left", "bottom"):
    sub_cov.spines[side].set_color(LINE)
sub_cov.tick_params(colors=TXT_2, length=3)

ax1.text(0.06, 0.088, "支持 Claude 4.6 · DeepSeek-V4.1-Flash · Qwen4-35B-A3B", fontsize=8.8, color=TXT_2, va="center")
ax1.text(0.06, 0.048, "github.com/weathon/ARD-Review", fontsize=10.5, fontweight="bold", color=CYAN, family="DejaVu Sans Mono", va="center")
ax1.text(0.94, 0.048, "向右滑动看实测案例 →", fontsize=8.8, color=TXT_3, ha="right", va="center")

fig_x1.savefig(XHS_DIR / "xhs_01_cover.png", dpi=200, facecolor=BG)
plt.close(fig_x1)


# Poster 2: Stacked High Oral vs Low Reject Dual Audit Comparison
fig_x2 = plt.figure(figsize=(6.0, 8.0), dpi=200, facecolor=BG)
ax2 = fig_x2.add_axes([0, 0, 1, 1])
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis("off")

ax2.text(0.055, 0.954, "高分 Oral vs. 零分 Reject 实测对比", fontsize=16.5, fontweight="bold", color=TXT_1, va="center")
ax2.text(0.055, 0.922, "ICLR 2026 样本外盲测 · 真实人类审稿分数与最终决议对照", fontsize=8.8, color=TXT_2, va="center")

# Top card (High Oral) & Bottom card (Low Reject)
for spec, cy0 in [(CASE_HIGH, 0.560), (CASE_LOW, 0.075)]:
    row = ds_by_id[spec["paper_id"]]
    p_acc = float(1.0 / (1.0 + np.exp(-np.clip(platt_a * row["pred_score"] + platt_b, -60.0, 60.0)))) * 100.0
    out_lbl, out_bg, out_tc = outcome_meta(row["gt_decision"])
    scores_str = ", ".join(str(v) for v in row["indiv_scores"])
    ch_box = 0.330

    draw_panel(ax2, 0.050, cy0, 0.900, ch_box, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
    draw_panel(ax2, 0.050, cy0 + 0.020, 0.010, ch_box - 0.040, fc=spec["accent"], ec="none", lw=0, r=0.004, zorder=3)

    ax2.text(0.080, cy0 + ch_box - 0.030, f"{spec['tag']}  ·  {row['paper_id']}", fontsize=7.6, fontweight="bold", color=spec["accent"], family="DejaVu Sans Mono", va="center")
    draw_tag(ax2, 0.925, cy0 + ch_box - 0.030, f"真实结果: {out_lbl}", out_bg, out_tc, fontsize=7.5, ha="right", pad=0.25)

    t_wrap = "\n".join(textwrap.wrap(spec["title"], width=44)[:2])
    ax2.text(0.080, cy0 + ch_box - 0.058, t_wrap, fontsize=11.0, fontweight="bold", color=TXT_1, va="top", linespacing=1.28)

    # Metric strip inside card
    draw_panel(ax2, 0.080, cy0 + 0.115, 0.845, 0.095, fc=PANEL_ALT, ec=LINE_SOFT, lw=0.9, r=0.014, zorder=2)
    ax2.text(0.105, cy0 + 0.188, "预测录取率", fontsize=7.4, color=TXT_3, va="center", zorder=3)
    ax2.text(0.105, cy0 + 0.145, f"{p_acc:.1f}%", fontsize=20.0, fontweight="bold", color=spec["accent"], va="center", zorder=3)

    ax2.text(0.415, cy0 + 0.188, "AI 评分", fontsize=7.4, color=TXT_3, va="center", zorder=3)
    ax2.text(0.415, cy0 + 0.145, f"{row['pred_score']:.1f} / 10", fontsize=15.0, fontweight="bold", color=CYAN, va="center", zorder=3)

    ax2.text(0.655, cy0 + 0.188, "真实人类评分", fontsize=7.4, color=TXT_3, va="center", zorder=3)
    ax2.text(0.655, cy0 + 0.145, f"{row['gt_avg_score']:.2f} [{scores_str}]", fontsize=10.5, fontweight="bold", color=TXT_1, va="center", zorder=3)

    # Concise bilingual verified takeaway (explicit clean line breaks)
    ax2.text(0.080, cy0 + 0.098, spec["zh_note"], fontsize=8.4, color=TXT_2, va="top", linespacing=1.48, zorder=3)

# Center strip between the two cases: full held-out ICLR 2026 scatter positioning both papers
draw_panel(ax2, 0.050, 0.425, 0.900, 0.115, fc=PANEL_ALT, ec=LINE, lw=1.0, r=0.016)
ax2.text(0.075, 0.520, "两篇论文在全部 ICLR 2026 样本外测试集中的位置分布", fontsize=8.2, fontweight="bold", color=TXT_1, va="center")
sub_mid = fig_x2.add_axes([0.13, 0.440, 0.79, 0.062])
sub_mid.set_facecolor(PANEL_ALT)
acc_mask = y_te == 1.0
sub_mid.scatter(x_te[~acc_mask] + jitter_x[~acc_mask], jitter_y[~acc_mask] - 0.42, s=8, color=ROSE, alpha=0.35, linewidths=0)
sub_mid.scatter(x_te[acc_mask] + jitter_x[acc_mask], jitter_y[acc_mask] + 0.42, s=8, color=EMERALD, alpha=0.42, linewidths=0)
sub_mid.axvline(ds_by_id[CASE_HIGH["paper_id"]]["pred_score"], color=EMERALD, lw=2.0, zorder=4)
sub_mid.axvline(ds_by_id[CASE_LOW["paper_id"]]["pred_score"], color=ROSE, lw=2.0, zorder=4)
sub_mid.scatter([ds_by_id[CASE_HIGH["paper_id"]]["pred_score"]], [0.42], s=75, facecolor=EMERALD, edgecolor=TXT_1, lw=1.3, zorder=5)
sub_mid.scatter([ds_by_id[CASE_LOW["paper_id"]]["pred_score"]], [-0.42], s=75, facecolor=ROSE, edgecolor=TXT_1, lw=1.3, zorder=5)
sub_mid.set_xlim(0.4, 7.8)
sub_mid.set_ylim(-1.0, 1.0)
sub_mid.set_xticks([1, 2, 3, 4, 5, 6, 7])
sub_mid.set_yticks([-0.42, 0.42])
sub_mid.set_yticklabels(["Reject", "Accept"], fontsize=7.0, color=TXT_2)
sub_mid.tick_params(axis="x", labelsize=7.0, colors=TXT_2)
for side in ("top", "right"):
    sub_mid.spines[side].set_visible(False)
for side in ("left", "bottom"):
    sub_mid.spines[side].set_color(LINE)

ax2.text(0.055, 0.035, "github.com/weathon/ARD-Review", fontsize=9.0, fontweight="bold", color=CYAN, family="DejaVu Sans Mono", va="center")
ax2.text(0.945, 0.035, "零训练重叠 · 样本外盲评", fontsize=8.0, color=TXT_3, ha="right", va="center")

fig_x2.savefig(XHS_DIR / "xhs_02_high_vs_low.png", dpi=200, facecolor=BG)
plt.close(fig_x2)


# Poster 3: Dark Obsidian 4x4 Matrix Wall (Portrait 3:4)
render_dark_wall(XHS_DIR / "xhs_03_wall_4x4.png", figsize=(9.0, 12.0), dpi=200, vertical=True)


# Poster 4: Architecture + Multi-Model Scoreboard (3:4)
fig_x4 = plt.figure(figsize=(6.0, 8.0), dpi=200, facecolor=BG)
ax4 = fig_x4.add_axes([0, 0, 1, 1])
ax4.set_xlim(0, 1)
ax4.set_ylim(0, 1)
ax4.axis("off")

ax4.text(0.055, 0.952, "为什么双阶段核查 + 锚点校准更准？", fontsize=16.0, fontweight="bold", color=TXT_1, va="center")
ax4.text(0.055, 0.918, "ARD-Review 核心架构与多模型实测成绩", fontsize=9.0, color=TXT_2, va="center")

# Top architecture flow (3 clean dark blocks with downward arrows)
steps = [
    ("STAGE 01", "严厉审稿人分块精读 (Harsh Critic)", "不一次性塞入全文，透过沙盒 read_file / grep_file 逐段推理，\n先系统性列出论文的所有潜在缺陷与疑点。", ORANGE, 0.770),
    ("STAGE 02", "原文核查 + 万篇锚点比价 (Merger + RAG)", "逐条回查原文删掉幻觉批评；先提交草稿再多轮检索\n10,000+ 真实审稿锚点，靠横向对比定分。", CYAN, 0.625),
    ("CALIBRATE", "样本外逻辑回归映射 P(Accept)", "在独立非分层 ICLR 2026 集合上拟合 2 参数逻辑回归，\n将代理分数映射为具备区分度的录取机率。", EMERALD, 0.480),
]
for stag, stitle, sdesc, scol, sy in steps:
    draw_panel(ax4, 0.055, sy, 0.890, 0.115, fc=PANEL, ec=LINE, lw=1.0, r=0.016)
    draw_tag(ax4, 0.080, sy + 0.088, stag, PANEL_ALT, scol, fontsize=7.0, mono=True, pad=0.22)
    ax4.text(0.235, sy + 0.088, stitle, fontsize=9.4, fontweight="bold", color=TXT_1, va="center")
    ax4.text(0.080, sy + 0.058, sdesc, fontsize=8.0, color=TXT_2, va="top", linespacing=1.42)

ax4.annotate("", xy=(0.50, 0.742), xytext=(0.50, 0.768), arrowprops=dict(arrowstyle="->", color=TXT_3, lw=1.6))
ax4.annotate("", xy=(0.50, 0.597), xytext=(0.50, 0.623), arrowprops=dict(arrowstyle="->", color=TXT_3, lw=1.6))

# Bottom Panel 1: Multi-Model Alignment (exact paper Table 2 & Table 5 + Qwen4-35B)
draw_panel(ax4, 0.055, 0.275, 0.890, 0.175, fc=PANEL, ec=LINE, lw=1.0, r=0.016)
ax4.text(0.080, 0.422, "多模型分数相关性 (ICLR 2026 Pearson r · 虚线为单人 0.603)", fontsize=9.2, fontweight="bold", color=TXT_1, va="center")
sub_m4 = fig_x4.add_axes([0.28, 0.290, 0.62, 0.108])
sub_m4.set_facecolor(PANEL)
sub_m4.axvline(0.6025, color=ORANGE, linestyle="--", lw=1.1, zorder=4)
sub_m4.barh(range(4), [0.595, r_qwen, 0.700, 0.718], height=0.58, color=[CYAN, BLUE, TEAL, EMERALD], zorder=3)
for i, v in enumerate([0.595, r_qwen, 0.700, 0.718]):
    sub_m4.text(v + 0.02, i, f"{v:.3f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=TXT_1)
sub_m4.set_yticks(range(4))
sub_m4.set_yticklabels(["DeepSeek-V4.1", "Qwen4-35B", "Sonnet 4.6", "Opus 4.6"], fontsize=8.0, fontweight="bold", color=TXT_2)
sub_m4.set_xlim(0, 0.86)
sub_m4.set_xticks([])
for side in ("top", "right", "bottom"):
    sub_m4.spines[side].set_visible(False)
sub_m4.spines["left"].set_color(LINE)
sub_m4.tick_params(length=0, pad=5)

# Bottom Panel 2: Head-to-Head Blind Judge Win Rate
draw_panel(ax4, 0.055, 0.072, 0.890, 0.180, fc=PANEL, ec=LINE, lw=1.0, r=0.016)
ax4.text(0.080, 0.224, "审稿品质盲评胜率（总胜率 80.1%）", fontsize=9.8, fontweight="bold", color=TXT_1, va="center")
sub_w4 = fig_x4.add_axes([0.29, 0.088, 0.61, 0.112])
sub_w4.set_facecolor(PANEL)
sub_w4.axvline(50.0, color=LINE, linestyle="--", lw=1.0)
sub_w4.barh(range(4), [52.2, 75.3, 94.1, 98.7], height=0.58, color=[TXT_3, BLUE, CYAN, EMERALD])
for i, v in enumerate([52.2, 75.3, 94.1, 98.7]):
    sub_w4.text(v + 2.0, i, f"{v:.1f}%", va="center", ha="left", fontsize=8.2, fontweight="bold", color=TXT_1)
sub_w4.set_yticks(range(4))
sub_w4.set_yticklabels(["CSPaper", "DeepReviewer v2", "Direct Single-Pass", "DeepReviewer 14B"], fontsize=7.8, fontweight="bold", color=TXT_2)
sub_w4.set_xlim(0, 120)
sub_w4.set_xticks([])
for side in ("top", "right", "bottom"):
    sub_w4.spines[side].set_visible(False)
sub_w4.spines["left"].set_color(LINE)
sub_w4.tick_params(length=0, pad=4)

ax4.text(0.055, 0.034, "github.com/weathon/ARD-Review", fontsize=9.0, fontweight="bold", color=CYAN, family="DejaVu Sans Mono", va="center")
ax4.text(0.945, 0.034, "MIT Open Source", fontsize=8.2, color=TXT_3, ha="right", va="center")

fig_x4.savefig(XHS_DIR / "xhs_04_method_and_models.png", dpi=200, facecolor=BG)
plt.close(fig_x4)

print("Generated all original dark-observatory README & Xiaohongshu graphics.", flush=True)
