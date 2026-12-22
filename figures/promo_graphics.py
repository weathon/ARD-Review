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

# 16 strictly non-stratified ICLR 2026 submissions from iclr2026_test400
WALL_PAPERS = [
    ("kW0SudrQEQ", "Frozen Policy Iteration: Efficient RL under Linear Realizability"),
    ("a7Qa4CcHak", "Terminal-Bench: Benchmarking Agents on Realistic CLI Tasks"),
    ("vH7OAPZ2dR", "GLASS Flows: Transition Sampling for Flow & Diffusion Alignment"),
    ("MFDkLbcydi", "Taming Imperfect Process Verifiers: A Sampling View on Backtracking"),
    ("NRWUAo075J", "GneissWeb: Preparing High-Quality Data for LLMs at Scale"),
    ("EplNy91Xqh", "SimpleTIR: End-to-End RL for Multi-Turn Tool-Integrated Reasoning"),
    ("MpeyjgWbKt", "Coupling Experts and Routers in Mixture-of-Experts via Auxiliary Loss"),
    ("RtS4UqSmNt", "Steering the Herd: LLM-Based Control of Social Learning"),
    ("fSE0rUngCX", "Multimodal Policy Internalization for Conversational Agents"),
    ("GNnk6DlxsT", "MedBlink: Probing Basic Perception in Multimodal Medical LMs"),
    ("oXYZHg7HiZ", "Interactive Post-Training for Vision-Language-Action Models"),
    ("gdZ6J5hZzF", "Sequences of Logits Reveal the Low-Rank Structure of Language Models"),
    ("2Epwf39xsY", "Bounded Working Memory for LLMs: Reproducing Human Recall Dynamics"),
    ("Z14gV0qz5r", "Quantization-Enhanced HNSW for Scalable Approximate Vector Search"),
    ("a8uipkMIZN", "Escaping Local Optima in MSE toward Global Convergence"),
    ("cIebzj4z1f", "KTAD: Knowledge Trust-Aware Adaptive Dropout"),
]

# Two strictly non-stratified ICLR 2026 audit dossiers verified against on-disk Qwen4-35B-A3B reviews
CASE_HIGH = {
    "paper_id": "vH7OAPZ2dR",
    "tag": "CASE 01 · HIGH-CONFIDENCE ORAL",
    "title": "GLASS Flows: Transition Sampling for Alignment of Flow and Diffusion Models",
    "accent": EMERALD,
    "accent_bg": EMERALD_BG,
    "audit_lines": [
        "CRITIC  -> Flagged missing DDIM-eta baseline & SMC vs. BoN noise margin.",
        "MERGER  -> Verified closed-form single-NFE Prop. 1 & negative FKS report.",
        "ANCHORS -> Placed at top of 6.0-6.5 FM cluster (EFYb8SsRi7, XTHQqS7ObC).",
    ],
    "zh_note": "核查后确认单步闭式重参数化（Prop. 1）与 DDPM/FM/DDIM 统一推导成立，\n亦保留基线缺失与 SMC 噪声明细，锚点定位在 6.5 高分录取区。",
}

CASE_LOW = {
    "paper_id": "cIebzj4z1f",
    "tag": "CASE 02 · CLEAR STRUCTURAL REJECT",
    "title": "KTAD: Knowledge Trust-Aware Adaptive Dropout",
    "accent": ROSE,
    "accent_bg": ROSE_BG,
    "audit_lines": [
        "CRITIC  -> Flagged per-channel claim vs. scalar dropout & Table 2 duplicates.",
        "MERGER  -> Verified Eqs. 6-9 collapse to scalar & bitwise-identical cells.",
        "ANCHORS -> Bracketed below 3.20 anchor (M9xrC0QD5L) at 2.0-2.5 band.",
    ],
    "zh_note": "逐段查证发现宣称的逐通道信任度在公式 6-9 塌缩为标量，\n且 Table 2 出现完全重复数值与错误效率指标，锚点定位在 2.0 拒稿区。",
}


# %% Mechanical leaf helpers for CSV loading, exact logistic OOF calibration, and dark UI primitives
def load_csv_rows(path: Path, allowed_ids: set[str] | None = None, deduplicate: bool = False) -> list[dict]:
    """Read valid [0, 10] scored rows with binary Accept/Reject labels."""
    rows = []
    seen = set()
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            pid = r["paper_id"].strip()
            if allowed_ids is not None and pid not in allowed_ids:
                continue
            if deduplicate and pid in seen:
                continue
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
            seen.add(pid)
            rows.append({
                "paper_id": pid,
                "pred_score": pred,
                "gt_avg_score": gt_avg,
                "gt_decision": r["gt_decision"].strip(),
                "gt_binary": gt_bin,
                "y": 1.0 if gt_bin == "Accept" else 0.0,
                "indiv_scores": indiv,
            })
    return rows


def fit_platt(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exact MLE 2-parameter logistic regression P(Accept | s) = sigmoid(a * s + b)."""
    a, b = 1.0, -5.0
    for _ in range(50):
        z = np.clip(a * x + b, -60.0, 60.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-12)
        g0 = float(np.sum((p - y) * x))
        g1 = float(np.sum(p - y))
        h00 = float(np.sum(w * x * x))
        h01 = float(np.sum(w * x))
        h11 = float(np.sum(w))
        det = h00 * h11 - h01 * h01
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a -= da
        b -= db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return a, b


def paper_grouped_oof_logistic(rows: list[dict], seed: int = 42):
    """5-fold paper-grouped OOF logistic P(Accept | score) returning per-row probs and fold params."""
    pids = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pids))
    fold_of = {pids[idx]: int(k % 5) for k, idx in enumerate(perm)}

    x = np.array([r["pred_score"] for r in rows], dtype=np.float64)
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    folds = np.array([fold_of[r["paper_id"]] for r in rows], dtype=np.int64)

    p_oof = np.zeros_like(y)
    fold_params = {}
    for k in range(5):
        tr = folds != k
        te = folds == k
        a_k, b_k = fit_platt(x[tr], y[tr])
        fold_params[k] = (a_k, b_k)
        p_oof[te] = 1.0 / (1.0 + np.exp(-np.clip(a_k * x[te] + b_k, -60.0, 60.0)))
    return x, y, p_oof, fold_of, fold_params


def loo_pearson(rows: list[dict]) -> tuple[float, float]:
    """Return (AI -> rest mean Pearson r, Human 1 -> rest mean Pearson r)."""
    ai_loo, h_loo, rest_loo = [], [], []
    for r in rows:
        ind = r["indiv_scores"]
        if len(ind) < 2:
            continue
        s = sum(ind)
        m = len(ind)
        for v in ind:
            ai_loo.append(r["pred_score"])
            h_loo.append(float(v))
            rest_loo.append((s - v) / (m - 1))
    return (
        float(np.corrcoef(ai_loo, rest_loo)[0, 1]),
        float(np.corrcoef(h_loo, rest_loo)[0, 1]),
    )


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


# %% Load strictly non-stratified runs & fit 5-fold paper-grouped OOF logistic models
non_strat_ids = {
    line.strip()
    for line in (RESULTS_DIR / "iclr2026_non_strat_ids.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
}

# Non-stratified iclr2026_test400 runs
ds_t400_rows = load_csv_rows(RESULTS_DIR / "deepseek-v4.1-flash_iclr2026_test400_x4.csv")
qwen_t400_rows = load_csv_rows(RESULTS_DIR / "qwen4-35b-a3b_iclr2026_test400.csv", deduplicate=True)

x_ds, y_ds, p_ds_oof, ds_fold_of, ds_fold_params = paper_grouped_oof_logistic(ds_t400_rows, seed=42)
x_qw, y_qw, p_qw_oof, qw_fold_of, qw_fold_params = paper_grouped_oof_logistic(qwen_t400_rows, seed=42)

# Per-paper mean DeepSeek-V4.1-Flash scores + OOF P(Accept) for the 4x4 wall
ds_by_pid = {}
for r in ds_t400_rows:
    pid = r["paper_id"]
    ds_by_pid.setdefault(pid, {"scores": [], "row": r})["scores"].append(r["pred_score"])
ds_paper_map = {}
for pid, d in ds_by_pid.items():
    mean_s = float(np.mean(d["scores"]))
    a_k, b_k = ds_fold_params[ds_fold_of[pid]]
    p_acc = float(1.0 / (1.0 + np.exp(-np.clip(a_k * mean_s + b_k, -60.0, 60.0)))) * 100.0
    entry = dict(d["row"])
    entry["pred_score"] = mean_s
    entry["oof_p_acc"] = p_acc
    ds_paper_map[pid] = entry

# Per-paper Qwen4 map + OOF P(Accept) for the verified audit dossiers
qwen_paper_map = {}
for r, p_val in zip(qwen_t400_rows, p_qw_oof):
    entry = dict(r)
    entry["oof_p_acc"] = float(p_val) * 100.0
    qwen_paper_map[r["paper_id"]] = entry

# 5-fold OOF score bins for DeepSeek-V4.1-Flash on strictly non-stratified test400
x_ds_bin = np.round(x_ds * 2.0) / 2.0
bin_specs = [
    ("≤3.0", x_ds_bin <= 3.0),
    ("3.5", x_ds_bin == 3.5),
    ("4.0", x_ds_bin == 4.0),
    ("4.5", x_ds_bin == 4.5),
    ("5.0", x_ds_bin == 5.0),
    ("5.5", x_ds_bin == 5.5),
    ("6.0", x_ds_bin == 6.0),
    ("≥6.5", x_ds_bin >= 6.5),
]
bin_labels, bin_pred_p, bin_true_p = [], [], []
for lbl, mask in bin_specs:
    if np.any(mask):
        bin_labels.append(lbl)
        bin_pred_p.append(float(np.mean(p_ds_oof[mask])) * 100.0)
        bin_true_p.append(float(np.mean(y_ds[mask])) * 100.0)

# Strictly non-stratified ICLR 2026 backbone LOO Pearson r (deduplicated)
r_sonnet_ns, r_human_ns = loo_pearson(load_csv_rows(RESULTS_DIR / "claude.csv", non_strat_ids, deduplicate=True))
r_qwen_ns, _ = loo_pearson(load_csv_rows(RESULTS_DIR / "qwen4-35b-a3b.csv", non_strat_ids, deduplicate=True))
r_ds41_ns, _ = loo_pearson(load_csv_rows(RESULTS_DIR / "deepseek-v4.1-flash.csv", non_strat_ids, deduplicate=True))
r_glm_ns, _ = loo_pearson(load_csv_rows(RESULTS_DIR / "glm-5.3-flash.csv", non_strat_ids, deduplicate=True))


# %% 1. README Hero Observatory Banner (figures/hero_summary.png) — 100% Non-Stratified
fig = plt.figure(figsize=(14.5, 5.4), dpi=220, facecolor=BG)
bg = fig.add_axes([0, 0, 1, 1])
bg.set_xlim(0, 1)
bg.set_ylim(0, 1)
bg.axis("off")

# Left column: Wordmark + 3 strictly non-stratified KPI telemetry cards
draw_panel(bg, 0.018, 0.045, 0.330, 0.910, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.040, 0.898, "NON-STRATIFIED ICLR BENCHMARK", fontsize=8.0, fontweight="bold", color=CYAN, family="DejaVu Sans Mono")
bg.text(0.040, 0.822, "ARD-Review", fontsize=26.0, fontweight="bold", color=TXT_1, va="center")
bg.text(0.040, 0.735, "Harsh Critic -> Verification Merger\n10,000+ Human-Review Anchor RAG\nOut-of-Sample Logistic Calibration", fontsize=9.0, color=TXT_2, va="top", linespacing=1.45)

kpis = [
    ("0.364*", "SONNET 4.6 LOO PEARSON r", "vs. Human 0.187 on ICLR 2026 (p < 0.05)", EMERALD, 0.445),
    ("0.448*", "DEEPSEEK-V4.1 (4x) LOO r", "vs. Human 0.233 · Acceptance AUROC 0.755", ORANGE, 0.265),
    ("0.045", "5-FOLD OOF CALIBRATION ECE", "Non-Stratified ICLR 2026 · 2-Param Logistic", CYAN, 0.085),
]
for val, k_title, k_sub, acc_col, ky in kpis:
    draw_panel(bg, 0.036, ky, 0.294, 0.148, fc=PANEL_ALT, ec=LINE_SOFT, lw=0.9, r=0.014, zorder=2)
    draw_panel(bg, 0.036, ky + 0.016, 0.006, 0.116, fc=acc_col, ec="none", lw=0, r=0.003, zorder=3)
    bg.text(0.054, ky + 0.074, val, fontsize=18.5, fontweight="bold", color=acc_col, va="center", zorder=4)
    bg.text(0.145, ky + 0.098, k_title, fontsize=7.4, fontweight="bold", color=TXT_1, va="center", zorder=4)
    bg.text(0.145, ky + 0.046, k_sub, fontsize=6.9, color=TXT_2, va="center", zorder=4)

# Right top stage: 5-Fold OOF Non-Stratified Calibration Bar Comparison
draw_panel(bg, 0.366, 0.435, 0.616, 0.520, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.386, 0.908, "NON-STRATIFIED ICLR 2026 CALIBRATION (5-FOLD OOF) · DEEPSEEK-V4.1-FLASH", fontsize=8.4, fontweight="bold", color=TXT_1, family="DejaVu Sans Mono")
draw_tag(bg, 0.964, 0.908, "5-FOLD OOF", CYAN_BG, CYAN, fontsize=7.5, ha="right", mono=True, pad=0.25)

ax_cal = fig.add_axes([0.415, 0.505, 0.545, 0.345])
ax_cal.set_facecolor(PANEL)
xp = np.arange(len(bin_labels), dtype=np.float64)
ax_cal.bar(xp - 0.18, bin_true_p, width=0.34, color=ORANGE, edgecolor="none", label="Observed Accept Rate", zorder=3)
ax_cal.bar(xp + 0.18, bin_pred_p, width=0.34, color=CYAN, edgecolor="none", label="Predicted P(Accept) [OOF]", zorder=3)
ax_cal.set_xticks(xp)
ax_cal.set_xticklabels(bin_labels, fontsize=8.8, color=TXT_1, fontweight="bold")
ax_cal.set_ylim(0, 102)
ax_cal.set_yticks([0, 25, 50, 75, 100])
ax_cal.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.0, color=TXT_2)
ax_cal.grid(True, axis="y", color=LINE_SOFT, lw=0.8, zorder=0)
ax_cal.legend(loc="upper left", frameon=False, fontsize=8.4, labelcolor=TXT_1, ncol=2)
for side in ("top", "right"):
    ax_cal.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax_cal.spines[side].set_color(LINE)
ax_cal.tick_params(colors=TXT_2, length=3)

# Right bottom left: Non-Stratified Backbone LOO Pearson r
draw_panel(bg, 0.366, 0.045, 0.298, 0.360, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.384, 0.362, "BACKBONE ALIGNMENT (LOO r)", fontsize=7.8, fontweight="bold", color=TXT_1, family="DejaVu Sans Mono")
bg.text(0.648, 0.362, f"┄ Human {r_human_ns:.3f}", fontsize=6.9, fontweight="bold", color=ORANGE, ha="right", va="center")
ax_m = fig.add_axes([0.464, 0.085, 0.182, 0.238])
ax_m.set_facecolor(PANEL)
m_lbls = ["GLM-5.3", "DeepSeek-V4.1", "Qwen4-35B", "Sonnet 4.6"]
m_vals = [r_glm_ns, r_ds41_ns, r_qwen_ns, r_sonnet_ns]
m_cols = [TXT_3, CYAN, BLUE, EMERALD]
ax_m.axvline(r_human_ns, color=ORANGE, linestyle="--", lw=1.1, zorder=4)
ax_m.barh(range(4), m_vals, height=0.55, color=m_cols, zorder=3)
for i, v in enumerate(m_vals):
    sfx = "*" if i == 3 else ""
    ax_m.text(v + 0.012, i, f"{v:.3f}{sfx}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=TXT_1)
ax_m.set_yticks(range(4))
ax_m.set_yticklabels(m_lbls, fontsize=7.6, color=TXT_2, fontweight="bold")
ax_m.set_xlim(0, 0.48)
ax_m.set_xticks([])
for side in ("top", "right", "bottom"):
    ax_m.spines[side].set_visible(False)
ax_m.spines["left"].set_color(LINE)
ax_m.tick_params(length=0, pad=5)

# Right bottom right: Non-Stratified ICLR 2026 vs. Baselines (Table 1 LOO Pearson r)
draw_panel(bg, 0.680, 0.045, 0.302, 0.360, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
bg.text(0.698, 0.362, "VS. BASELINES (LOO r)", fontsize=7.8, fontweight="bold", color=TXT_1, family="DejaVu Sans Mono")
bg.text(0.968, 0.362, "┄ Human 0.187", fontsize=6.9, fontweight="bold", color=ORANGE, ha="right", va="center")
ax_w = fig.add_axes([0.795, 0.082, 0.168, 0.244])
ax_w.set_facecolor(PANEL)
w_lbls = ["Direct Review", "DeepRev-14B", "CSPaper", "Ours (DS)", "DeepRev-V2", "Ours (Sonnet)"]
w_vals = [0.178, 0.203, 0.281, 0.301, 0.315, 0.364]
w_cols = [TXT_3, TXT_3, BLUE, CYAN, BLUE, EMERALD]
ax_w.axvline(0.187, color=ORANGE, linestyle="--", lw=1.1, zorder=4)
ax_w.barh(range(6), w_vals, height=0.60, color=w_cols, zorder=3)
for i, v in enumerate(w_vals):
    sfx = "*" if i == 5 else ""
    ax_w.text(
        v + 0.012,
        i,
        f"{v:.3f}{sfx}",
        va="center",
        ha="left",
        fontsize=7.2,
        fontweight="bold",
        color=TXT_1,
        bbox=dict(facecolor=PANEL, edgecolor="none", pad=0.8),
        zorder=5,
    )
ax_w.set_yticks(range(6))
ax_w.set_yticklabels(w_lbls, fontsize=7.1, color=TXT_2, fontweight="bold")
ax_w.set_xlim(0, 0.49)
ax_w.set_xticks([])
for side in ("top", "right", "bottom"):
    ax_w.spines[side].set_visible(False)
ax_w.spines["left"].set_color(LINE)
ax_w.tick_params(length=0, pad=5)

fig.savefig(OUT_DIR / "hero_summary.png", dpi=220, facecolor=BG)
plt.close(fig)


# %% 2. Horizontal Split Audit Dossiers (figures/high_low_showcase.png) — Strictly Non-Stratified Qwen4-35B-A3B
fig_hl = plt.figure(figsize=(14.5, 7.6), dpi=220, facecolor=BG)
bg_hl = fig_hl.add_axes([0, 0, 1, 1])
bg_hl.set_xlim(0, 1)
bg_hl.set_ylim(0, 1)
bg_hl.axis("off")

bg_hl.text(0.022, 0.955, "ICLR 2026 NON-STRATIFIED AUDIT DOSSIERS", fontsize=14.5, fontweight="bold", color=TXT_1, va="center")
bg_hl.text(0.978, 0.955, "Qwen4-35B-A3B (Open-Weight) · 5-Fold OOF Calibration · Real OpenReview scores & outcomes", fontsize=8.6, color=TXT_2, ha="right", va="center")

rng_dist = np.random.default_rng(7)
jitter_y = rng_dist.uniform(-0.34, 0.34, size=len(x_qw))
jitter_x = rng_dist.uniform(-0.14, 0.14, size=len(x_qw))

for spec, y_bot in [(CASE_HIGH, 0.495), (CASE_LOW, 0.045)]:
    row = qwen_paper_map[spec["paper_id"]]
    p_acc = row["oof_p_acc"]
    out_lbl, out_bg, out_tc = outcome_meta(row["gt_decision"])
    scores_str = ", ".join(str(v) for v in row["indiv_scores"])
    h_strip = 0.415

    draw_panel(bg_hl, 0.020, y_bot, 0.960, h_strip, fc=PANEL, ec=LINE, lw=1.1, r=0.018)
    draw_panel(bg_hl, 0.020, y_bot + 0.025, 0.006, h_strip - 0.050, fc=spec["accent"], ec="none", lw=0, r=0.003, zorder=3)

    bg_hl.text(0.042, y_bot + h_strip - 0.038, f"{spec['tag']}   |   OpenReview {row['paper_id']}", fontsize=8.2, fontweight="bold", color=spec["accent"], family="DejaVu Sans Mono", va="center")
    draw_tag(bg_hl, 0.960, y_bot + h_strip - 0.038, f"ACTUAL ICLR 2026: {out_lbl}  (Human {row['gt_avg_score']:.2f} [{scores_str}])", out_bg, out_tc, fontsize=7.8, ha="right", mono=True, pad=0.28)

    bg_hl.text(0.042, y_bot + h_strip - 0.088, spec["title"], fontsize=13.0, fontweight="bold", color=TXT_1, va="center")
    bg_hl.plot([0.042, 0.960], [y_bot + h_strip - 0.125, y_bot + h_strip - 0.125], color=LINE_SOFT, lw=0.9)

    bg_hl.text(0.042, y_bot + 0.252, "CALIBRATED P(ACCEPT) [OOF]", fontsize=7.4, fontweight="bold", color=TXT_3, family="DejaVu Sans Mono")
    bg_hl.text(0.042, y_bot + 0.165, f"{p_acc:.1f}%", fontsize=30.0, fontweight="bold", color=spec["accent"], va="center")
    draw_panel(bg_hl, 0.042, y_bot + 0.102, 0.195, 0.018, fc=TRACK, ec="none", lw=0, r=0.007, zorder=2)
    draw_panel(bg_hl, 0.042, y_bot + 0.102, max(0.012, 0.195 * (p_acc / 100.0)), 0.018, fc=spec["accent"], ec="none", lw=0, r=0.007, zorder=3)
    bg_hl.text(0.042, y_bot + 0.058, f"AI Score: {row['pred_score']:.1f} / 10   ·   Human Avg: {row['gt_avg_score']:.2f}", fontsize=8.4, fontweight="bold", color=TXT_1)
    bg_hl.text(0.042, y_bot + 0.026, "Non-stratified base acceptance rate: 39.6%", fontsize=7.4, color=TXT_3)

    bg_hl.text(0.268, y_bot + 0.252, "POSITION IN NON-STRATIFIED ICLR 2026 POOL", fontsize=7.4, fontweight="bold", color=TXT_3, family="DejaVu Sans Mono")
    ax_d = fig_hl.add_axes([0.268, y_bot + 0.055, 0.295, 0.175])
    ax_d.set_facecolor(PANEL_ALT)
    acc_mask = y_qw == 1.0
    ax_d.scatter(x_qw[~acc_mask] + jitter_x[~acc_mask], jitter_y[~acc_mask] - 0.45, s=11, color=ROSE, alpha=0.38, linewidths=0, label="Reject")
    ax_d.scatter(x_qw[acc_mask] + jitter_x[acc_mask], jitter_y[acc_mask] + 0.45, s=11, color=EMERALD, alpha=0.45, linewidths=0, label="Accept")
    ax_d.axvline(row["pred_score"], color=spec["accent"], lw=2.2, zorder=4)
    y_pin = 0.45 if row["y"] == 1.0 else -0.45
    ax_d.scatter([row["pred_score"]], [y_pin], s=115, facecolor=spec["accent"], edgecolor=TXT_1, lw=1.6, zorder=5)
    ax_d.set_xlim(1.0, 7.6)
    ax_d.set_ylim(-1.05, 1.05)
    ax_d.set_xticks([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
    ax_d.set_yticks([-0.45, 0.45])
    ax_d.set_yticklabels(["Reject", "Accept"], fontsize=7.5, color=TXT_2, fontweight="bold")
    ax_d.set_xlabel("Qwen4-35B-A3B Score", fontsize=7.5, color=TXT_2)
    ax_d.tick_params(axis="x", labelsize=7.4, colors=TXT_2)
    for side in ("top", "right"):
        ax_d.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_d.spines[side].set_color(LINE)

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


# %% 3. Dark Obsidian 4x4 Non-Stratified Evaluation Matrix Wall (README + Xiaohongshu Portrait)
def render_dark_wall(out_path: Path, figsize: tuple[float, float], dpi: int, vertical: bool = False):
    fig_w = plt.figure(figsize=figsize, dpi=dpi, facecolor=BG)
    ax = fig_w.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    if vertical:
        ax.text(0.032, 0.964, "ICLR 2026 非分层 4×4 实测墙", fontsize=17.5, fontweight="bold", color=TXT_1, va="center")
        ax.text(0.032, 0.935, "ARD-Review (DeepSeek-V4.1-Flash) 5 折样本外预测录取率 vs. 真实人类均分与结果", fontsize=8.8, color=TXT_2, va="center")
    else:
        ax.text(0.022, 0.962, "ICLR 2026 NON-STRATIFIED PREDICTION MATRIX (4×4)", fontsize=14.6, fontweight="bold", color=TXT_1, va="center")
        ax.text(0.022, 0.934, "DeepSeek-V4.1-Flash 5-fold OOF P(Accept) & mean AI score vs. real ICLR 2026 reviewer avg & outcome", fontsize=8.9, color=TXT_2, va="center")
        draw_tag(ax, 0.978, 0.962, "REJECT", ROSE_BG, ROSE, fontsize=7.4, ha="right", mono=True, pad=0.24)
        draw_tag(ax, 0.916, 0.962, "POSTER", TEAL_BG, TEAL, fontsize=7.4, ha="right", mono=True, pad=0.24)
        draw_tag(ax, 0.854, 0.962, "ORAL", EMERALD_BG, EMERALD, fontsize=7.4, ha="right", mono=True, pad=0.24)

    left, right = (0.032, 0.968) if vertical else (0.022, 0.978)
    top, bottom = 0.902, 0.048
    gap_x = 0.014
    gap_y = 0.016
    cw = (right - left - 3 * gap_x) / 4.0
    ch = (top - bottom - 3 * gap_y) / 4.0

    for idx, (pid, short_title) in enumerate(WALL_PAPERS):
        row = ds_paper_map[pid]
        r_idx, c_idx = idx // 4, idx % 4
        x0 = left + c_idx * (cw + gap_x)
        y0 = top - (r_idx + 1) * ch - r_idx * gap_y

        p_acc = row["oof_p_acc"]
        out_lbl, out_bg, out_tc = outcome_meta(row["gt_decision"])
        bar_col = EMERALD if p_acc >= 68.0 else (CYAN if p_acc >= 45.0 else ROSE)

        draw_panel(ax, x0, y0, cw, ch, fc=PANEL, ec=LINE, lw=1.0, r=0.013, zorder=1)

        ax.text(x0 + 0.011, y0 + ch - 0.024, pid, fontsize=6.9 if not vertical else 6.4, color=TXT_3, family="DejaVu Sans Mono", va="center", zorder=3)
        draw_tag(ax, x0 + cw - 0.010, y0 + ch - 0.024, out_lbl, out_bg, out_tc, fontsize=6.4 if not vertical else 5.8, ha="right", mono=True, pad=0.20, zorder=3)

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

        p_y = y0 + ch * 0.30
        ax.text(x0 + 0.011, p_y + 0.010, f"{p_acc:.1f}%", fontsize=15.0 if not vertical else 13.0, fontweight="bold", color=bar_col, va="bottom", zorder=3)
        ax.text(x0 + cw - 0.011, p_y + 0.014, "OOF P(ACC)", fontsize=5.9 if not vertical else 5.3, color=TXT_3, family="DejaVu Sans Mono", ha="right", va="bottom", zorder=3)
        track_w = cw - 0.022
        draw_panel(ax, x0 + 0.011, p_y - 0.008, track_w, 0.010, fc=TRACK, ec="none", lw=0, r=0.004, zorder=2)
        draw_panel(ax, x0 + 0.011, p_y - 0.008, max(0.008, track_w * (p_acc / 100.0)), 0.010, fc=bar_col, ec="none", lw=0, r=0.004, zorder=3)

        ax.text(x0 + 0.011, y0 + 0.018, f"AI {row['pred_score']:.2f}", fontsize=7.5 if not vertical else 6.6, color=TXT_2, family="DejaVu Sans Mono", fontweight="bold", va="bottom", zorder=3)
        ax.text(x0 + cw - 0.011, y0 + 0.018, f"Human {row['gt_avg_score']:.2f}", fontsize=7.7 if not vertical else 6.7, color=TXT_1, family="DejaVu Sans Mono", fontweight="bold", ha="right", va="bottom", zorder=3)

    foot_l = "16 篇均为非分层随机抽样 ICLR 2026 论文（含 Oral / Poster / 边界与拒稿样本），概率来自 5 折样本外校准" if vertical else "All 16 submissions are non-stratified ICLR 2026 papers with 5-fold paper-grouped OOF P(Accept) (includes borderline cases)."
    ax.text(left, 0.020, foot_l, fontsize=7.7 if not vertical else 7.2, color=TXT_3, va="center")
    ax.text(right, 0.020, "github.com/weathon/ARD-Review", fontsize=8.0 if not vertical else 7.6, color=CYAN, fontweight="bold", family="DejaVu Sans Mono", ha="right", va="center")

    fig_w.savefig(out_path, dpi=dpi, facecolor=BG)
    plt.close(fig_w)


render_dark_wall(OUT_DIR / "iclr2026_wall_4x4.png", figsize=(15.0, 10.6), dpi=220, vertical=False)


# %% 4. Xiaohongshu 3:4 Vertical Posters (1200 x 1600 px @ 200 dpi) — 100% Non-Stratified
# Poster 1: Bold Dark Tech Cover Poster
fig_x1 = plt.figure(figsize=(6.0, 8.0), dpi=200, facecolor=BG)
ax1 = fig_x1.add_axes([0, 0, 1, 1])
ax1.set_xlim(0, 1)
ax1.set_ylim(0, 1)
ax1.axis("off")

draw_tag(ax1, 0.06, 0.945, "NON-STRATIFIED ICLR BENCHMARK", CYAN_BG, CYAN, fontsize=8.0, mono=True, pad=0.30)
ax1.text(0.94, 0.945, "ARD-Review", fontsize=11.0, fontweight="bold", color=TXT_2, family="DejaVu Sans Mono", ha="right", va="center")

ax1.text(0.06, 0.870, "开源 AI 审稿，非分层真实盲测", fontsize=20.5, fontweight="bold", color=TXT_1, va="center")
ax1.text(0.06, 0.812, "双阶段核查审稿 + 万篇真实论文锚点校准\nICLR 2026 非分层随机抽样真实成绩单", fontsize=10.3, color=TXT_2, va="top", linespacing=1.45)

kpi_boxes = [
    (0.06, "0.364*", "Sonnet 4.6 相关性", "对比人类单审 0.187", EMERALD),
    (0.365, "0.448*", "DeepSeek-V4.1 4x", "对比人类单审 0.233", ORANGE),
    (0.67, "0.045", "5 折校准 ECE", "录取 AUC 0.755", CYAN),
]
for bx, bval, blbl, bsub, bcol in kpi_boxes:
    draw_panel(ax1, bx, 0.595, 0.270, 0.145, fc=PANEL, ec=LINE, lw=1.1, r=0.018)
    draw_panel(ax1, bx + 0.015, 0.728, 0.240, 0.008, fc=bcol, ec="none", lw=0, r=0.004, zorder=3)
    ax1.text(bx + 0.135, 0.678, bval, fontsize=19.5, fontweight="bold", color=bcol, ha="center", va="center")
    ax1.text(bx + 0.135, 0.635, blbl, fontsize=8.2, fontweight="bold", color=TXT_1, ha="center", va="center")
    ax1.text(bx + 0.135, 0.610, bsub, fontsize=7.0, color=TXT_3, ha="center", va="center")

draw_panel(ax1, 0.06, 0.135, 0.88, 0.425, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
ax1.text(0.09, 0.526, "ICLR 2026 非分层 5 折样本外：预测 vs. 真实录取率", fontsize=10.2, fontweight="bold", color=TXT_1, va="center")
ax1.text(0.09, 0.494, "DeepSeek-V4.1-Flash · 按论文分组 5 折交叉验证逻辑回归", fontsize=8.0, color=TXT_2, va="center")

sub_cov = fig_x1.add_axes([0.14, 0.205, 0.76, 0.255])
sub_cov.set_facecolor(PANEL)
xp = np.arange(len(bin_labels), dtype=np.float64)
sub_cov.bar(xp - 0.18, bin_true_p, width=0.35, color=ORANGE, edgecolor="none", label="真实录取率 (Observed)", zorder=3)
sub_cov.bar(xp + 0.18, bin_pred_p, width=0.35, color=CYAN, edgecolor="none", label="5 折样本外预测 (OOF)", zorder=3)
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

ax1.text(0.06, 0.088, "支持 Claude Sonnet 4.6 · DeepSeek-V4.1-Flash · Qwen4-35B-A3B", fontsize=8.5, color=TXT_2, va="center")
ax1.text(0.06, 0.048, "github.com/weathon/ARD-Review", fontsize=10.5, fontweight="bold", color=CYAN, family="DejaVu Sans Mono", va="center")
ax1.text(0.94, 0.048, "向右滑动看实测案例 →", fontsize=8.8, color=TXT_3, ha="right", va="center")

fig_x1.savefig(XHS_DIR / "xhs_01_cover.png", dpi=200, facecolor=BG)
plt.close(fig_x1)


# Poster 2: Stacked High Oral vs Low Reject Dual Audit Comparison (Strictly Non-Stratified Qwen4-35B-A3B)
fig_x2 = plt.figure(figsize=(6.0, 8.0), dpi=200, facecolor=BG)
ax2 = fig_x2.add_axes([0, 0, 1, 1])
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis("off")

ax2.text(0.055, 0.954, "高分 Oral vs. 低分 Reject 非分层实测", fontsize=16.0, fontweight="bold", color=TXT_1, va="center")
ax2.text(0.055, 0.922, "ICLR 2026 非分层测试集 · Qwen4-35B-A3B 开源权重 5 折样本外实测", fontsize=8.5, color=TXT_2, va="center")

for spec, cy0 in [(CASE_HIGH, 0.560), (CASE_LOW, 0.075)]:
    row = qwen_paper_map[spec["paper_id"]]
    p_acc = row["oof_p_acc"]
    out_lbl, out_bg, out_tc = outcome_meta(row["gt_decision"])
    scores_str = ", ".join(str(v) for v in row["indiv_scores"])
    ch_box = 0.330

    draw_panel(ax2, 0.050, cy0, 0.900, ch_box, fc=PANEL, ec=LINE, lw=1.1, r=0.020)
    draw_panel(ax2, 0.050, cy0 + 0.020, 0.010, ch_box - 0.040, fc=spec["accent"], ec="none", lw=0, r=0.004, zorder=3)

    ax2.text(0.080, cy0 + ch_box - 0.030, f"{spec['tag']}  ·  {row['paper_id']}", fontsize=7.6, fontweight="bold", color=spec["accent"], family="DejaVu Sans Mono", va="center")
    draw_tag(ax2, 0.925, cy0 + ch_box - 0.030, f"真实结果: {out_lbl}", out_bg, out_tc, fontsize=7.5, ha="right", pad=0.25)

    t_wrap = "\n".join(textwrap.wrap(spec["title"], width=44)[:2])
    ax2.text(0.080, cy0 + ch_box - 0.058, t_wrap, fontsize=11.0, fontweight="bold", color=TXT_1, va="top", linespacing=1.28)

    draw_panel(ax2, 0.080, cy0 + 0.115, 0.845, 0.095, fc=PANEL_ALT, ec=LINE_SOFT, lw=0.9, r=0.014, zorder=2)
    ax2.text(0.105, cy0 + 0.188, "OOF 预测录取率", fontsize=7.3, color=TXT_3, va="center", zorder=3)
    ax2.text(0.105, cy0 + 0.145, f"{p_acc:.1f}%", fontsize=20.0, fontweight="bold", color=spec["accent"], va="center", zorder=3)

    ax2.text(0.415, cy0 + 0.188, "AI 评分", fontsize=7.4, color=TXT_3, va="center", zorder=3)
    ax2.text(0.415, cy0 + 0.145, f"{row['pred_score']:.1f} / 10", fontsize=15.0, fontweight="bold", color=CYAN, va="center", zorder=3)

    ax2.text(0.655, cy0 + 0.188, "真实人类评分", fontsize=7.4, color=TXT_3, va="center", zorder=3)
    ax2.text(0.655, cy0 + 0.145, f"{row['gt_avg_score']:.2f} [{scores_str}]", fontsize=10.5, fontweight="bold", color=TXT_1, va="center", zorder=3)

    ax2.text(0.080, cy0 + 0.098, spec["zh_note"], fontsize=8.3, color=TXT_2, va="top", linespacing=1.48, zorder=3)

draw_panel(ax2, 0.050, 0.425, 0.900, 0.115, fc=PANEL_ALT, ec=LINE, lw=1.0, r=0.016)
ax2.text(0.075, 0.520, "两篇论文在非分层 ICLR 2026 测试集中的位置分布", fontsize=8.2, fontweight="bold", color=TXT_1, va="center")
sub_mid = fig_x2.add_axes([0.13, 0.440, 0.79, 0.062])
sub_mid.set_facecolor(PANEL_ALT)
acc_mask = y_qw == 1.0
sub_mid.scatter(x_qw[~acc_mask] + jitter_x[~acc_mask], jitter_y[~acc_mask] - 0.42, s=8, color=ROSE, alpha=0.35, linewidths=0)
sub_mid.scatter(x_qw[acc_mask] + jitter_x[acc_mask], jitter_y[acc_mask] + 0.42, s=8, color=EMERALD, alpha=0.42, linewidths=0)
sub_mid.axvline(qwen_paper_map[CASE_HIGH["paper_id"]]["pred_score"], color=EMERALD, lw=2.0, zorder=4)
sub_mid.axvline(qwen_paper_map[CASE_LOW["paper_id"]]["pred_score"], color=ROSE, lw=2.0, zorder=4)
sub_mid.scatter([qwen_paper_map[CASE_HIGH["paper_id"]]["pred_score"]], [0.42], s=75, facecolor=EMERALD, edgecolor=TXT_1, lw=1.3, zorder=5)
sub_mid.scatter([qwen_paper_map[CASE_LOW["paper_id"]]["pred_score"]], [-0.42], s=75, facecolor=ROSE, edgecolor=TXT_1, lw=1.3, zorder=5)
sub_mid.set_xlim(1.0, 7.6)
sub_mid.set_ylim(-1.0, 1.0)
sub_mid.set_xticks([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5])
sub_mid.set_yticks([-0.42, 0.42])
sub_mid.set_yticklabels(["Reject", "Accept"], fontsize=7.0, color=TXT_2)
sub_mid.tick_params(axis="x", labelsize=7.0, colors=TXT_2)
for side in ("top", "right"):
    sub_mid.spines[side].set_visible(False)
for side in ("left", "bottom"):
    sub_mid.spines[side].set_color(LINE)

ax2.text(0.055, 0.035, "github.com/weathon/ARD-Review", fontsize=9.0, fontweight="bold", color=CYAN, family="DejaVu Sans Mono", va="center")
ax2.text(0.945, 0.035, "非分层抽样 · 5 折样本外校准", fontsize=8.0, color=TXT_3, ha="right", va="center")

fig_x2.savefig(XHS_DIR / "xhs_02_high_vs_low.png", dpi=200, facecolor=BG)
plt.close(fig_x2)


# Poster 3: Dark Obsidian 4x4 Matrix Wall (Portrait 3:4)
render_dark_wall(XHS_DIR / "xhs_03_wall_4x4.png", figsize=(9.0, 12.0), dpi=200, vertical=True)


# Poster 4: Architecture + Non-Stratified Multi-Model & Baseline Scoreboard (3:4)
fig_x4 = plt.figure(figsize=(6.0, 8.0), dpi=200, facecolor=BG)
ax4 = fig_x4.add_axes([0, 0, 1, 1])
ax4.set_xlim(0, 1)
ax4.set_ylim(0, 1)
ax4.axis("off")

ax4.text(0.055, 0.952, "为什么双阶段核查 + 锚点校准更准？", fontsize=16.0, fontweight="bold", color=TXT_1, va="center")
ax4.text(0.055, 0.918, "ARD-Review 核心架构与 ICLR 2026 非分层实测成绩", fontsize=8.9, color=TXT_2, va="center")

steps = [
    ("STAGE 01", "严厉审稿人分块精读 (Harsh Critic)", "不一次性塞入全文，透过沙盒 read_file / grep_file 逐段推理，\n先系统性列出论文的所有潜在缺陷与疑点。", ORANGE, 0.770),
    ("STAGE 02", "原文核查 + 万篇锚点比价 (Merger + RAG)", "逐条回查原文删掉幻觉批评；先提交草稿再多轮检索\n10,000+ 真实审稿锚点，靠横向对比定分。", CYAN, 0.625),
    ("CALIBRATE", "非分层 5 折样本外逻辑回归映射 P(Accept)", "在非分层随机抽样 ICLR 2026 集合上拟合 2 参数逻辑回归，\n将代理分数映射为校准录取机率（ECE 0.045）。", EMERALD, 0.480),
]
for stag, stitle, sdesc, scol, sy in steps:
    draw_panel(ax4, 0.055, sy, 0.890, 0.115, fc=PANEL, ec=LINE, lw=1.0, r=0.016)
    draw_tag(ax4, 0.080, sy + 0.088, stag, PANEL_ALT, scol, fontsize=7.0, mono=True, pad=0.22)
    ax4.text(0.235, sy + 0.088, stitle, fontsize=9.3, fontweight="bold", color=TXT_1, va="center")
    ax4.text(0.080, sy + 0.058, sdesc, fontsize=8.0, color=TXT_2, va="top", linespacing=1.42)

ax4.annotate("", xy=(0.50, 0.742), xytext=(0.50, 0.768), arrowprops=dict(arrowstyle="->", color=TXT_3, lw=1.6))
ax4.annotate("", xy=(0.50, 0.597), xytext=(0.50, 0.623), arrowprops=dict(arrowstyle="->", color=TXT_3, lw=1.6))

# Bottom Panel 1: Non-Stratified Multi-Model LOO Pearson r
draw_panel(ax4, 0.055, 0.275, 0.890, 0.175, fc=PANEL, ec=LINE, lw=1.0, r=0.016)
ax4.text(0.080, 0.422, f"多模型留一相关性 (ICLR 2026 非分层 LOO r · 虚线人类 {r_human_ns:.3f})", fontsize=8.8, fontweight="bold", color=TXT_1, va="center")
sub_m4 = fig_x4.add_axes([0.28, 0.290, 0.62, 0.108])
sub_m4.set_facecolor(PANEL)
m4_vals = [r_glm_ns, r_ds41_ns, r_qwen_ns, r_sonnet_ns]
sub_m4.axvline(r_human_ns, color=ORANGE, linestyle="--", lw=1.1, zorder=4)
sub_m4.barh(range(4), m4_vals, height=0.58, color=[TXT_3, CYAN, BLUE, EMERALD], zorder=3)
for i, v in enumerate(m4_vals):
    sfx = "*" if i == 3 else ""
    sub_m4.text(v + 0.012, i, f"{v:.3f}{sfx}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=TXT_1)
sub_m4.set_yticks(range(4))
sub_m4.set_yticklabels(["GLM-5.3", "DeepSeek-V4.1", "Qwen4-35B", "Sonnet 4.6"], fontsize=8.0, fontweight="bold", color=TXT_2)
sub_m4.set_xlim(0, 0.46)
sub_m4.set_xticks([])
for side in ("top", "right", "bottom"):
    sub_m4.spines[side].set_visible(False)
sub_m4.spines["left"].set_color(LINE)
sub_m4.tick_params(length=0, pad=5)

# Bottom Panel 2: Non-Stratified Baseline Comparison (Table 1 LOO Pearson r)
draw_panel(ax4, 0.055, 0.072, 0.890, 0.180, fc=PANEL, ec=LINE, lw=1.0, r=0.016)
ax4.text(0.080, 0.224, "同集基线对比 (ICLR 2026 非分层 LOO r · 虚线人类 0.187)", fontsize=8.9, fontweight="bold", color=TXT_1, va="center")
sub_w4 = fig_x4.add_axes([0.29, 0.084, 0.61, 0.120])
sub_w4.set_facecolor(PANEL)
w4_lbls = ["Direct Review", "DeepReviewer-14B", "CSPaper", "Ours (DeepSeek)", "DeepReviewer-V2", "Ours (Sonnet 4.6)"]
w4_vals = [0.178, 0.203, 0.281, 0.301, 0.315, 0.364]
w4_cols = [TXT_3, TXT_3, BLUE, CYAN, BLUE, EMERALD]
sub_w4.axvline(0.187, color=ORANGE, linestyle="--", lw=1.1, zorder=4)
sub_w4.barh(range(6), w4_vals, height=0.60, color=w4_cols, zorder=3)
for i, v in enumerate(w4_vals):
    sfx = "*" if i == 5 else ""
    sub_w4.text(
        v + 0.012,
        i,
        f"{v:.3f}{sfx}",
        va="center",
        ha="left",
        fontsize=7.6,
        fontweight="bold",
        color=TXT_1,
        bbox=dict(facecolor=PANEL, edgecolor="none", pad=0.8),
        zorder=5,
    )
sub_w4.set_yticks(range(6))
sub_w4.set_yticklabels(w4_lbls, fontsize=7.4, fontweight="bold", color=TXT_2)
sub_w4.set_xlim(0, 0.46)
sub_w4.set_xticks([])
for side in ("top", "right", "bottom"):
    sub_w4.spines[side].set_visible(False)
sub_w4.spines["left"].set_color(LINE)
sub_w4.tick_params(length=0, pad=4)

ax4.text(0.055, 0.034, "github.com/weathon/ARD-Review", fontsize=9.0, fontweight="bold", color=CYAN, family="DejaVu Sans Mono", va="center")
ax4.text(0.945, 0.034, "MIT Open Source", fontsize=8.2, color=TXT_3, ha="right", va="center")

fig_x4.savefig(XHS_DIR / "xhs_04_method_and_models.png", dpi=200, facecolor=BG)
plt.close(fig_x4)

print("Generated all non-stratified README & Xiaohongshu graphics.", flush=True)
