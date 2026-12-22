# ARD-Review

**Agentic peer review built on two-stage verification and anchor-corpus calibration.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.19869-b31b1b.svg)](https://arxiv.org/abs/2612.19869)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-2563eb.svg)](https://ard-review-web.vercel.app/)
[![CSPaper](https://img.shields.io/badge/CSPaper-Online%20Venue-0f766e.svg)](https://cspaper.org/review?venue=ARD-Review)
[![Anchor Dataset](https://img.shields.io/badge/HF%20Dataset-10k%20Anchors-f59e0b.svg)](https://huggingface.co/datasets/weathon/ard-review-embeddings)
[![License: MIT](https://img.shields.io/badge/License-MIT-0d9488.svg)](LICENSE)

ARD-Review reads a manuscript incrementally from disk, verifies every drafted critique back against the source text, and grounds its numeric score by retrieving and comparing real human-reviewed anchor papers from a 10,000+ paper corpus. Raw agent scores are then mapped out-of-sample onto acceptance probabilities via a two-parameter logistic calibrator. All results reported below are evaluated strictly on **non-stratified** random ICLR evaluation sets.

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

## Main Benchmark Results (Non-Stratified ICLR 2026 & ICLR 2027)

### Score Prediction vs. Human Reviewers & Baselines

Correlation with leave-one-out human reviewer means (`1 → rest mean`), full average human score (`Avg Score`), and acceptance `AUROC` on the non-stratified ICLR 2026 and ICLR 2027 evaluation sets:

| Dataset | Method | LOO Pearson r | LOO Spearman ρ | Avg Score ρ / r | AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ICLR 2026** | *Human (1 → rest mean)* | *0.187* | *0.162* | — | *0.689* |
| | Direct Review | 0.178 | 0.181 | 0.205 / 0.204 | 0.639 |
| | DeepReviewer-14B | 0.203 | 0.216 | 0.222 / 0.201 | 0.641 |
| | CSPaper | 0.281 | 0.284 | 0.323 / 0.314 | 0.696 |
| | DeepReviewer-V2 | 0.315 | 0.314\* | 0.350 / 0.349 | 0.713 |
| | CSPaper-Online¹ | 0.552\* | 0.554\* | 0.621 / 0.613 | 0.910 |
| | Ours (DeepSeek) | 0.301 | 0.301\* | 0.317 / 0.323 | 0.643 |
| | **Ours (Sonnet 4.6)** | **0.364\*** | **0.346\*** | **0.379 / 0.398** | 0.698 |
| **ICLR 2027** | *Human (1 → rest mean)* | *0.266* | *0.271* | — | *0.741* |
| | Ours (DeepSeek) | 0.261 | 0.245 | 0.274 / 0.289 | 0.629 |

*\* Statistically significant difference vs. Human (`1 → rest mean`) at `p < 0.05` via paired paper-level bootstrap. Human AUROC is reported for reference without direct comparison because individual human reviewer scores directly enter the conference acceptance decision. ¹ CSPaper-Online is excluded from boldface due to online data leakage documented in the paper.*

### Backbone Generalization (Non-Stratified ICLR 2026)

Performance of ARD-Review across proprietary and open-weight backbones on the non-stratified ICLR 2026 benchmark split and the larger non-stratified ICLR 2026 calibration split:

| Evaluation Split | Backbone Model | LOO Pearson r | LOO Spearman ρ | Avg Score ρ / r | AUROC | MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **ICLR 2026 Non-Stratified** | *Human (1 → rest mean)* | *0.183* | *0.157* | — | — | — |
| | **Claude Sonnet 4.6** | **0.363\*** | **0.344\*** | **0.378 / 0.397** | **0.696** | 1.37 |
| | **Qwen4-35B-A3B** *(open-weight)* | 0.302 | 0.286 | 0.313 / 0.333 | 0.647 | **0.92** |
| | **DeepSeek-V4.1-Flash** | 0.291 | 0.284 | 0.308 / 0.317 | 0.661 | 0.98 |
| | **GLM-5.3-Flash** | 0.257 | 0.248 | 0.267 / 0.282 | 0.648 | 1.29 |
| | **DeepSeek-V4-Flash** | 0.230 | 0.221 | 0.229 / 0.254 | 0.629 | 1.15 |
| **ICLR 2026 Non-Stratified (400-paper)** | *Human (1 → rest mean)* | *0.233* | *0.215* | — | — | — |
| | **DeepSeek-V4.1-Flash (4-run avg)** | **0.448\*** | **0.420\*** | **0.447 / 0.485** | **0.755** | 0.89 |
| | **DeepSeek-V4.1-Flash (single run)** | 0.420\* | 0.394\* | 0.419 / 0.456 | 0.742 | 0.92 |
| | **Qwen4-35B-A3B (single run)** | 0.419\* | 0.390\* | 0.419 / 0.451 | 0.730 | **0.89** |

*\* `p < 0.05` vs. Human (`1 → rest mean`) on the same split via paired paper-level bootstrap.*

---

## Out-of-Sample Non-Stratified Acceptance Calibration & Case Audit

Fitting a two-parameter logistic map `P(Accept | score) = sigmoid(a * score + b)` and evaluating strictly out-of-fold via **5-fold paper-grouped cross-validation** on the non-stratified ICLR 2026 evaluation set (zero paper overlap between training and validation folds):

| Model | Reference File | Logistic Fit (`a, b`) | ECE | Brier | NLL | OOF ROC-AUC | Accuracy (P ≥ 0.5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash** | `deepseek-v4.1-flash_iclr2026_test400_x4.csv` | `0.902, -4.271` | 0.0450 | 0.2047 | 0.5962 | 0.7269 *(4× avg: 0.755)* | 68.4% |
| **Qwen4-35B-A3B** | `qwen4-35b-a3b_iclr2026_test400.csv` | `0.971, -5.045` | 0.0447 | 0.2049 | 0.5985 | 0.7187 *(score: 0.730)* | 68.7% |

### Case Dossiers: High-Confidence Oral vs. Structural Reject

![ICLR 2026 Non-Stratified Audit Dossiers](figures/high_low_showcase.png)

### 4×4 Non-Stratified Prediction Matrix

![ICLR 2026 Non-Stratified Prediction Matrix 4x4](figures/iclr2026_wall_4x4.png)

<details>
<summary><strong>Expand individual non-stratified calibration scatter plots &amp; score-bin bar charts</strong></summary>

#### DeepSeek-V4.1-Flash (5-Fold OOF Logistic Calibration)
![DeepSeek-V4.1-Flash calibration scatter](figures/deepseek_v41_calibration_curve.png)
![DeepSeek-V4.1-Flash score bar chart](figures/deepseek_v41_score_barchart.png)

#### Qwen4-35B-A3B (5-Fold OOF Logistic Calibration)
![Qwen4-35B-A3B calibration scatter](figures/qwen4_calibration_curve.png)
![Qwen4-35B-A3B score bar chart](figures/qwen4_score_barchart.png)

#### Claude Sonnet 4.6 &amp; DeepSeek-V4.1-Flash (Non-Stratified Score Alignment &amp; Outcome Composition)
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
skills/
  ard-review/                                    two-subagent Agent Skill + optional calibration search helper
results/                                         predictions & public outcomes only (zero paper/review text)
  iclr2026_non_strat_ids.txt                     non-stratified ICLR 2026 benchmark paper IDs
  claude.csv · deepseek.csv · glm-5.3-flash.csv
  deepseek-v4.1-flash.csv · deepseek-v4.1-flash_iclr2026_test400_x4.csv
  qwen4-35b-a3b.csv · qwen4-35b-a3b_iclr2026_test400.csv
figures/
  promo_graphics.py                              telemetry banner, audit dossiers, 4x4 matrix & social posters
  logistic_calibration.py                        5-fold OOF logistic calibration curves & score-bin bar charts
  pipeline.py · calibration_scatter.py · accept_rate_bars.py
```

Released under the [MIT License](LICENSE). Paper DOI: https://doi.org/10.13140/RG.2.2.34444.48005.
