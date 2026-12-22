# ARD-Review

**Agentic peer review built on two-stage verification and anchor-corpus calibration.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.19869-b31b1b.svg)](https://arxiv.org/abs/2612.19869)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-2563eb.svg)](https://ard-review-web.vercel.app/)
[![CSPaper](https://img.shields.io/badge/CSPaper-Online%20Venue-0f766e.svg)](https://cspaper.org/review?venue=ARD-Review)
[![Anchor Dataset](https://img.shields.io/badge/HF%20Dataset-10k%20Anchors-f59e0b.svg)](https://huggingface.co/datasets/weathon/ard-review-embeddings)
[![License: MIT](https://img.shields.io/badge/License-MIT-0d9488.svg)](LICENSE)


ARD-Review reads a manuscript incrementally from disk, verifies every drafted critique back against the source text, and grounds its numeric score by retrieving and comparing real human-reviewed anchor papers from a 10,000+ paper corpus. Raw agent scores are then mapped out-of-sample onto acceptance probabilities via a two-parameter logistic calibrator.

![ARD-Review Telemetry Summary](figures/hero_summary.png)

---
## Star History

<a href="https://www.star-history.com/?repos=weathon%2Fard-review&type=timeline&legend=bottom-right">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=weathon/ard-review&type=timeline&theme=dark&legend=bottom-right" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=weathon/ard-review&type=timeline&legend=bottom-right" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=weathon/ard-review&type=timeline&legend=bottom-right" />
 </picture>
</a>

## Try It Online, as an Agent Skill, or Run Locally

- **Live Web Demo:** https://ard-review-web.vercel.app/ *(shared daily free demo budget; browser-native PDF parsing, 10k ICLR 2026 anchor retrieval, and DeepSeek-V4.1-Flash; source: [ard-review-web](https://github.com/weathon/ard-review-web))*
- **CSPaper:** https://cspaper.org/review?venue=ARD-Review
- **Agent Skill (Claude Code, OpenAI Codex, Antigravity, Cursor):**

```bash
npx skills add weathon/ARD-Review
```

The [`ard-review`](skills/ard-review/SKILL.md) skill reproduces the exact two-stage agent architecture inside any subagent-capable coding agent: the orchestrator dispatches an isolated **Harsh Critic** subagent (progressive chunked reading) followed by an isolated **Merger / Area Chair** subagent (claim-by-claim verification and final 0–10 scoring, without acceptance-probability calibration). It runs zero-dependency by default, and includes an optional [`scripts/calibration_search.py`](skills/ard-review/scripts/calibration_search.py) helper for 10,000-paper ICLR 2026 anchor calibration.

- **Local CLI:**

```bash
git clone https://github.com/weathon/ARD-Review.git
cd ARD-Review
pip install -r requirements.txt
cp .env.example .env                     # configure API key & models (no silent defaults)
python code/download_calibration_corpus.py
./run_openai.sh /abs/path/to/paper.pdf   # or ./run_claude.sh for Claude Agent SDK
```

---

## Main Benchmark Results (ICLR 2026 & ICLR 2027)

### Score Prediction on ICLR 2026

| Method | Spearman ρ | Pearson r | MAE | Bias | AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Simple Review | 0.3928 | 0.4227 | 1.7905 | +0.5910 | 0.6708 |
| Direct Review | 0.4644 | 0.5117 | 2.0198 | +1.6588 | 0.7186 |
| Naive (LOO Mean) | — | — | 1.4471 | 0.0000 | — |
| Split Agents | 0.5100 | 0.5549 | 1.6329 | +1.2629 | 0.7051 |
| No-Calibration | 0.5052 | 0.5512 | 1.7358 | +1.4724 | 0.7031 |
| CSPaper-Online¹ | 0.7725 | 0.7588 | 0.9824 | +0.4236 | 0.9275 |
| CSPaper | 0.5650\* | 0.5713\* | 1.4157† | +0.9120 | 0.7455 |
| CSPaper Ranking | 0.5102 | 0.5262 | — | — | 0.7517 |
| DeepReviewer-V2 | 0.5167 | 0.5587 | 1.6959 | +1.4053 | 0.7545 |
| DeepReviewer-14B | 0.4547 | 0.5223 | 1.7046 | +1.3471 | 0.6966 |
| *Human (one-vs-rest)* | *0.5612* | *0.6025* | *1.4986* | — | — |
| *Human (one-vs-one)* | *0.4625* | *0.4831* | *1.7064* | — | *0.8096* |
| **Ours (DeepSeek)** | 0.5487\* | 0.6137\* | **1.3335†** | +0.8336 | 0.7417 |
| **Ours (Sonnet 4.6)** | **0.6376†** | **0.7000†** | 1.3636† | +1.0187 | **0.7879** |

*\* Significantly better than Human (one-vs-one); † significantly better than Human (one-vs-rest) (`p < 0.05`, paired paper-level bootstrap). ¹ CSPaper-Online is excluded from boldface and significance marks due to online data leakage documented in the paper.*

### Backbone Generalization

Performance of ARD-Review across proprietary and open-weight backbones on ICLR 2026 (`p`-values against Human one-vs-rest; individual human reviewer AUROC is `0.8096`):

| Backbone Model | Spearman ρ | Pearson r | AUROC |
| :--- | :---: | :---: | :---: |
| **Claude Opus 4.6** | **0.6611** (`p = 0.0010`) | **0.7176** (`p < 0.001`) | **0.8105** |
| **Claude Sonnet 4.6** | 0.6376 | 0.7000 | 0.7879 |
| **Qwen4-35B-A3B** *(open-weight release)* | 0.6001 | 0.6362 | 0.7535 |
| **DeepSeek-V4.1-Flash** | 0.5684 (`p = 0.8150`) | 0.5953 (`p = 0.8660`) | 0.7549 |
| **DeepSeek-V4-Flash** | 0.5487 (`p = 0.7690`) | 0.6137 (`p = 0.7020`) | 0.7417 |
| **GLM-5.3-Flash** | 0.5400 (`p = 0.7070`) | 0.5868 (`p = 0.7860`) | 0.7317 |
| **Qwen-3.6-27B** | 0.5115 (`p = 0.2270`) | 0.5814 (`p = 0.5570`) | 0.7488 |
| **Qwen-3.8-Flash-Next** | 0.5136 (`p = 0.2790`) | 0.5843 (`p = 0.6800`) | 0.7227 |

### Matched Comparison with a Held-Out Human Reviewer

One held-out human reviewer (`Human 1 -> rest mean`) vs. ARD-Review (`DeepSeek-V4.1-Flash-1017`, `AI -> rest mean`) predicting the mean score of the exact same remaining reviewers (95% CI and two-sided `p` from paired bootstrap):

| Dataset | Metric | Human 1 → rest mean | AI → rest mean | Diff (AI − Human) | p |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ICLR 2026 (non-stratified)** | Pearson r | 0.247 | **0.417** | **+0.170** [+0.058, +0.282] | **0.0026** |
| **ICLR 2026 (non-stratified)** | Spearman ρ | 0.226 | **0.390** | **+0.164** [+0.049, +0.278] | **0.0046** |
| **ICLR 2026 (stratified)** | Pearson r | 0.608 | 0.591 | −0.017 [−0.094, +0.062] | 0.691 |
| **ICLR 2026 (stratified)** | Spearman ρ | 0.568 | 0.532 | −0.036 [−0.123, +0.053] | 0.455 |
| **ICLR 2027** | Pearson r | 0.266 | 0.249 | −0.017 [−0.098, +0.067] | 0.696 |
| **ICLR 2027** | Spearman ρ | 0.258 | 0.238 | −0.020 [−0.101, +0.063] | 0.642 |

---

## Out-of-Sample ICLR 2026 Acceptance Calibration & Case Audit

Fitting a two-parameter logistic map `P(Accept | score) = sigmoid(a * score + b)` strictly on the non-stratified ICLR 2026 calibration split and evaluating out-of-sample on deduplicated stratified ICLR 2026 papers:

| Model | Calibration file | Held-out file | Logistic fit (`a, b`) | ECE | Brier | Negative log-likelihood | ROC-AUC | Accuracy (P ≥ 0.5) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash** | `deepseek-v4.1-flash_iclr2026_test400_x4.csv` | `deepseek-v4.1-flash.csv` | `0.902, -4.271` | 0.0648 | 0.1973 | 0.5749 | 0.7593 | 69.7% |
| **Qwen4-35B-A3B** | `qwen4-35b-a3b_iclr2026_test400.csv` | `qwen4-35b-a3b.csv` | `0.971, -5.045` | 0.0666 | 0.1971 | 0.5693 | 0.7535 | 67.9% |

### Case Dossiers: High-Confidence Oral vs. Structural Reject

![ICLR 2026 Held-Out Audit Dossiers](figures/high_low_showcase.png)

### 4×4 Held-Out Prediction Matrix

![ICLR 2026 Held-Out Prediction Matrix 4x4](figures/iclr2026_wall_4x4.png)

<details>
<summary><strong>Expand individual calibration scatter plots &amp; score-bin bar charts</strong></summary>

#### DeepSeek-V4.1-Flash (Logistic Calibration)
![DeepSeek-V4.1-Flash calibration scatter](figures/deepseek_v41_calibration_curve.png)
![DeepSeek-V4.1-Flash score bar chart](figures/deepseek_v41_score_barchart.png)

#### Qwen4-35B-A3B (Logistic Calibration)
![Qwen4-35B-A3B calibration scatter](figures/qwen4_calibration_curve.png)
![Qwen4-35B-A3B score bar chart](figures/qwen4_score_barchart.png)

#### Claude Sonnet 4.6 &amp; DeepSeek V4 Flash (Score Alignment &amp; Composition)
![Calibration scatter](figures/calibration_scatter.png)
![Accept rate bars](figures/accept_rate_bars.png)

</details>

---

## Architecture: Critique, Verify, Then Anchor

![ARD-Review Pipeline](figures/pipeline.png)

Neither stage receives the manuscript inline; both inspect the paper from disk through sandboxed `read_file` and `grep_file` tools so long papers are reasoned through section by section rather than skimmed in one context dump.

1. **Stage 1 — Harsh Critic (`prompts/harsh_critic.md`):** Reads sequentially in chunks, pausing after every chunk to check claims against evidence and surface every plausible weakness.
2. **Stage 2 — Verification & Calibration Merger (`prompts/merger.md`):** Re-checks every raised weakness directly against the paper text and discards unsubstantiated critiques. Before seeing any anchor paper, it commits `draft_review` to prevent post-hoc score rationalization, then runs up to 3 batched rounds of `calibration_search` (bracket plausible band -> narrow -> refine), reads top anchor reviews in full, and outputs `<score>` and `<decision>`.
3. **Runtime Calibration (`code/main.py`):** Automatically selects the matching reference set from `MERGER_MODEL`:
   - `claude_sdk:*` -> `results/claude.csv` (OLS + empirical acceptance rate at exact score and ±0.5 window).
   - `*qwen*` -> `results/qwen4-35b-a3b_iclr2026_test400.csv` (exact MLE logistic `P(Accept | score)`).
   - All other OpenAI-compatible models -> `results/deepseek-v4.1-flash_iclr2026_test400_x4.csv` (exact MLE logistic `P(Accept | score)`).

| Runtime | Model Prefix | Integration |
| :--- | :--- | :--- |
| OpenAI Agents SDK | Any plain model ID | `OpenAIResponsesModel` against any OpenAI-compatible API (default OpenRouter) |
| Claude Agent SDK | `claude_sdk:` | `ClaudeSDKClient` exposing sandboxed tools via in-process MCP server |

---

## Blind Pairwise Review Quality

Head-to-head review quality judged blindly by Claude Sonnet 4.6 across six deficiency categories with a single seeded coin flip controlling display order per match (human reviews are excluded because they evaluate an earlier submission revision than the final PDF):

| Baseline System | ARD-Review Win Rate | Wins / Matches |
| :--- | :---: | :---: |
| DeepReviewer 14B (meta review) | 0.987 | 387 / 392 |
| Direct single-pass review | 0.941 | 369 / 392 |
| DeepReviewer v2 | 0.753 | 295 / 392 |
| CSPaper | 0.522 | 204 / 391 |
| **Overall** | **0.801** | **1255 / 1567** |

---

## CLI Options & Corpus Setup

```bash
HARSH_MODEL="claude_sdk:claude-sonnet-4-6" \
MERGER_MODEL="claude_sdk:claude-sonnet-4-6" \
REASONING_EFFORT="max" \
EXTRACTOR_MODEL="deepseek/deepseek-v4-flash" \
python code/main.py --single_paper paper.pdf
```

| Flag | Description |
| :--- | :--- |
| `--single_paper PATH` | Target manuscript (`.pdf`, `.md`, or `.txt`; PDFs convert via Datalab API with references/appendix stripped) |
| `--no_cal` | Disable `calibration_search` anchor retrieval and score on paper merits alone |
| `--skip_calibration` | Skip mapping the raw score onto shipped reference calibration CSVs |

`python code/download_calibration_corpus.py` builds `datasets/deepreview_13k_calibration/<paper_id>.md` (~220 MB) from [DeepReview-13K](https://huggingface.co/datasets/WestlakeNLP/DeepReview-13K); pre-computed embeddings fetch automatically from [weathon/paper_embeddings](https://huggingface.co/datasets/weathon/paper_embeddings) on first run. Missing environment variables, missing corpus files, or empty agent turns raise loudly rather than falling back silently.

---

## Repository Layout

```
code/
  main.py                                        two-stage runner, CLI, logistic & empirical calibration
  tools.py                                       sandboxed file tools + calibration RAG index
  claude_merger.py                               Claude Agent SDK backend (MCP tools)
  paths.py                                       path resolution & Hugging Face asset loader
  download_calibration_corpus.py                 reconstructs DeepReview-13K anchor corpus
prompts/
  harsh_critic.md · merger.md · cal_with.md · cal_without.md · timeline.md
results/                                         predictions & public outcomes only (zero paper/review text)
  claude.csv · deepseek.csv · glm-5.3-flash.csv
  deepseek-v4.1-flash.csv · deepseek-v4.1-flash_iclr2026_test400_x4.csv
  qwen4-35b-a3b.csv · qwen4-35b-a3b_iclr2026_test400.csv
figures/
  promo_graphics.py                              telemetry banner, audit dossiers, 4x4 matrix & social posters
  logistic_calibration.py                        logistic calibration curves & score-bin bar charts
  pipeline.py · calibration_scatter.py · accept_rate_bars.py
```

Released under the [MIT License](LICENSE). Paper DOI: https://doi.org/10.13140/RG.2.2.34444.48005.
