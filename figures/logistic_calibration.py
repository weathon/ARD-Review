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
        RESULTS_DIR / "deepseek-v4.1-flash.csv",
    ),
    (
        "qwen4",
        "Qwen4-35B-A3B",
        RESULTS_DIR / "qwen4-35b-a3b_iclr2026_test400.csv",
        RESULTS_DIR / "qwen4-35b-a3b.csv",
    ),
]


# %% Mechanical leaf helper for reading score CSV rows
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


# %% Fit exact MLE logistic P(Accept | score) and generate calibration figures (PNG + PDF) for each model
for prefix, label, train_csv, test_csv in MODEL_SPECS:
    train_rows = load_valid_rows(train_csv)
    train_pids = {r["paper_id"] for r in train_rows}

    # Deduplicate held-out test set and exclude any paper_id appearing in the calibration training set
    seen_test = set()
    test_rows = []
    for r in load_valid_rows(test_csv):
        pid = r["paper_id"]
        if pid in train_pids or pid in seen_test:
            continue
        seen_test.add(pid)
        test_rows.append(r)

    x_tr = np.array([r["pred_score"] for r in train_rows], dtype=np.float64)
    y_tr = np.array([r["y"] for r in train_rows], dtype=np.float64)
    x_te = np.array([r["pred_score"] for r in test_rows], dtype=np.float64)
    y_te = np.array([r["y"] for r in test_rows], dtype=np.float64)
    assert len(x_tr) > 0 and len(x_te) > 0

    # Exact MLE logistic regression P(Accept | s) = sigmoid(a * s + b) via Newton-Raphson (IRLS)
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

    p_te = 1.0 / (1.0 + np.exp(-np.clip(platt_a * x_te + platt_b, -60.0, 60.0)))

    # Held-out calibration summary metrics (10-bin ECE, Brier, negative log-likelihood, Acc @ 0.5)
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b_idx in range(10):
        lo, hi = edges[b_idx], edges[b_idx + 1]
        mask = (p_te >= lo) & (p_te <= hi if b_idx == 9 else p_te < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(y_te)) * abs(float(np.mean(y_te[mask])) - float(np.mean(p_te[mask])))
    brier = float(np.mean((p_te - y_te) ** 2))
    p_clip = np.clip(p_te, 1e-6, 1.0 - 1e-6)
    nll = float(-np.mean(y_te * np.log(p_clip) + (1.0 - y_te) * np.log(1.0 - p_clip)))
    acc_05 = float(np.mean((p_te >= 0.5).astype(np.float64) == y_te))

    # Merge <= 3.0 and >= 7.0 score bins across both figures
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
    bin_labels = []
    bin_pred_p = []
    bin_true_p = []
    for lbl, mask in bin_specs:
        if np.any(mask):
            bin_labels.append(lbl)
            bin_pred_p.append(float(np.mean(p_te[mask])))
            bin_true_p.append(float(np.mean(y_te[mask])))

    # Figure 1: Calibration scatter (Predicted P vs Observed acceptance rate, clean points + diagonal)
    fig1, ax1 = plt.subplots(figsize=(6.4, 5.6), dpi=180)
    ax1.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#64748b", linewidth=1.5, label="Perfect Calibration")
    ax1.scatter(
        bin_pred_p,
        bin_true_p,
        s=62,
        color="#2563eb",
        edgecolors="white",
        linewidths=0.7,
        label=label,
        zorder=4,
    )
    ax1.set_xlabel("Predicted Acceptance Probability", fontsize=11)
    ax1.set_ylabel("Observed Acceptance Rate", fontsize=11)
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.03, 1.03)
    ax1.legend(loc="upper left", fontsize=9.5)
    ax1.grid(True, alpha=0.25)
    fig1.tight_layout()
    fig1.savefig(OUT_DIR / f"{prefix}_calibration_curve.png", dpi=180)
    fig1.savefig(OUT_DIR / f"{prefix}_calibration_curve.pdf")
    plt.close(fig1)

    # Figure 2: Grouped bar chart (AI Predicted Score vs Acceptance Rate, Ground Truth vs Logistic)
    fig2, ax2 = plt.subplots(figsize=(8.6, 4.8), dpi=180)
    x_pos = np.arange(len(bin_labels), dtype=np.float64)
    bar_w = 0.36
    ax2.bar(x_pos - bar_w / 2.0, [r * 100.0 for r in bin_true_p], width=bar_w, color="#f97316", edgecolor="white", label="Ground Truth")
    ax2.bar(x_pos + bar_w / 2.0, [r * 100.0 for r in bin_pred_p], width=bar_w, color="#2563eb", edgecolor="white", label="Predicted (Logistic)")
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
        f"[{prefix}] train={len(x_tr)} test_dedup={len(x_te)} a={platt_a:.6f} b={platt_b:.6f} mid={-platt_b / platt_a:.4f} ece={ece:.4f} brier={brier:.4f} nll={nll:.4f} acc05={acc_05:.4f}",
        flush=True,
    )
