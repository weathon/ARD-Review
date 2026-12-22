# %% Imports and run specifications
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent

MODEL_SPECS = [
    (
        "deepseek_v41",
        "DeepSeek-V4.1-Flash",
        RESULTS_DIR / "deepseek-v4.1-flash_iclr2026_test400_x4.csv",
        6.5,
    ),
    (
        "qwen4",
        "Qwen4-35B-A3B",
        RESULTS_DIR / "qwen4-35b-a3b_iclr2026_test400.csv",
        6.0,
    ),
]


# %% Mechanical leaf helpers for reading score CSV rows and exact MLE logistic fitting
def load_valid_rows(csv_path: Path) -> list[dict]:
    """Read valid [0, 10] scored rows with binary Accept/Reject outcomes from a reference CSV."""
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["paper_id"].strip()
            gt_bin = row["gt_binary"].strip()
            if gt_bin not in ("Accept", "Reject"):
                continue
            try:
                score = float(row["pred_score"])
            except (TypeError, ValueError):
                continue
            if 0.0 <= score <= 10.0:
                rows.append({"paper_id": pid, "pred_score": score, "y": 1.0 if gt_bin == "Accept" else 0.0})
    return rows


def fit_platt(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit exact MLE 2-parameter logistic P(Accept | s) = sigmoid(a * s + b) via Newton-Raphson."""
    platt_a, platt_b = 1.0, -5.0
    for _ in range(50):
        z = np.clip(platt_a * x + platt_b, -60.0, 60.0)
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
        platt_a -= da
        platt_b -= db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return platt_a, platt_b


def compute_auroc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact rank-based ROC-AUC with mid-rank tie handling."""
    pos = s[y == 1.0]
    neg = s[y == 0.0]
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


# %% 5-fold paper-grouped OOF logistic calibration on strictly non-stratified ICLR 2026
for prefix, label, data_csv, hi_cap in MODEL_SPECS:
    rows = load_valid_rows(data_csv)
    assert len(rows) > 0

    pids = sorted({r["paper_id"] for r in rows})
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(pids))
    fold_of = {pids[idx]: int(k % 5) for k, idx in enumerate(perm)}

    x_all = np.array([r["pred_score"] for r in rows], dtype=np.float64)
    y_all = np.array([r["y"] for r in rows], dtype=np.float64)
    folds = np.array([fold_of[r["paper_id"]] for r in rows], dtype=np.int64)

    p_oof = np.zeros_like(y_all)
    for k in range(5):
        tr = folds != k
        te = folds == k
        a_k, b_k = fit_platt(x_all[tr], y_all[tr])
        p_oof[te] = 1.0 / (1.0 + np.exp(-np.clip(a_k * x_all[te] + b_k, -60.0, 60.0)))

    platt_a, platt_b = fit_platt(x_all, y_all)

    # 10-bin ECE, Brier, negative log-likelihood, ROC-AUC, and Acc @ 0.5 (strictly out-of-fold)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_idx in range(10):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        mask = (p_oof >= lo) & (p_oof <= hi if b_idx == 9 else p_oof < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(y_all)) * abs(float(np.mean(y_all[mask])) - float(np.mean(p_oof[mask])))
    brier = float(np.mean((p_oof - y_all) ** 2))
    p_clip = np.clip(p_oof, 1e-6, 1.0 - 1e-6)
    nll = float(-np.mean(y_all * np.log(p_clip) + (1.0 - y_all) * np.log(1.0 - p_clip)))
    auc_oof = compute_auroc(y_all, p_oof)
    acc_05 = float(np.mean((p_oof >= 0.5).astype(np.float64) == y_all))

    # Merge sparse tail bins (<= 3.0 and >= hi_cap)
    x_bin = np.round(x_all * 2.0) / 2.0
    bin_specs = [("≤3.0", x_bin <= 3.0)]
    s_cur = 3.5
    while s_cur < hi_cap - 1e-6:
        bin_specs.append((f"{s_cur:.1f}", x_bin == s_cur))
        s_cur += 0.5
    bin_specs.append((f"≥{hi_cap:.1f}", x_bin >= hi_cap))

    bin_labels, bin_pred_p, bin_true_p = [], [], []
    for lbl, mask in bin_specs:
        if np.any(mask):
            bin_labels.append(lbl)
            bin_pred_p.append(float(np.mean(p_oof[mask])))
            bin_true_p.append(float(np.mean(y_all[mask])))

    # Figure 1: Out-of-fold calibration reliability scatter
    fig1, ax1 = plt.subplots(figsize=(6.4, 5.6), dpi=180)
    ax1.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#64748b", linewidth=1.5, label="Perfect Calibration")
    ax1.scatter(
        bin_pred_p,
        bin_true_p,
        s=68,
        color="#2563eb",
        edgecolors="white",
        linewidths=0.8,
        label=label,
        zorder=4,
    )
    ax1.set_xlabel("Predicted Acceptance Probability (5-Fold OOF)", fontsize=11)
    ax1.set_ylabel("Observed Acceptance Rate", fontsize=11)
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.03, 1.03)
    ax1.legend(loc="upper left", fontsize=9.5)
    ax1.grid(True, alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(OUT_DIR / f"{prefix}_calibration_curve.png", dpi=180)
    fig1.savefig(OUT_DIR / f"{prefix}_calibration_curve.pdf")
    plt.close(fig1)

    # Figure 2: Grouped bar chart (AI Predicted Score vs Observed & OOF Logistic Acceptance Rate)
    fig2, ax2 = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    x_pos = np.arange(len(bin_labels), dtype=np.float64)
    bar_w = 0.36
    ax2.bar(x_pos - bar_w / 2.0, [r * 100.0 for r in bin_true_p], width=bar_w, color="#f97316", edgecolor="white", label="Observed Accept Rate")
    ax2.bar(x_pos + bar_w / 2.0, [r * 100.0 for r in bin_pred_p], width=bar_w, color="#2563eb", edgecolor="white", label="Predicted (5-Fold OOF Logistic)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bin_labels, fontsize=10.5)
    ax2.set_xlabel("AI Predicted Score", fontsize=11)
    ax2.set_ylabel("Acceptance Rate (%)", fontsize=11)
    ax2.set_ylim(0.0, 102.0)
    ax2.legend(loc="upper left", fontsize=9.5)
    ax2.grid(True, axis="y", alpha=0.25)
    fig2.tight_layout()
    fig2.savefig(OUT_DIR / f"{prefix}_score_barchart.png", dpi=180)
    fig2.savefig(OUT_DIR / f"{prefix}_score_barchart.pdf")
    plt.close(fig2)

    print(
        f"[{prefix}] papers={len(pids)} rows={len(rows)} a={platt_a:.6f} b={platt_b:.6f} mid={-platt_b / platt_a:.4f} ece={ece:.4f} brier={brier:.4f} nll={nll:.4f} auc={auc_oof:.4f} acc05={acc_05:.4f}",
        flush=True,
    )
