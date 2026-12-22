# ARD-Review

**Agentic peer review built on two-stage verification and anchor-corpus calibration.**

[![arXiv](https://img.shields.io/badge/arXiv-2612.19869-b31b1b.svg)](https://arxiv.org/abs/2612.19869)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-2563eb.svg)](https://ard-review-web.vercel.app/)
[![CSPaper](https://img.shields.io/badge/CSPaper-Online%20Venue-0f766e.svg)](https://cspaper.org/review?venue=ARD-Review)
[![Anchor Dataset](https://img.shields.io/badge/HF%20Dataset-10k%20Anchors-f59e0b.svg)](https://huggingface.co/datasets/weathon/ard-review-embeddings)
[![License: MIT](https://img.shields.io/badge/License-MIT-0d9488.svg)](LICENSE)

ARD-Review reads a manuscript incrementally from disk, verifies every drafted critique back against the source text, and grounds its numeric score by retrieving and comparing real human-reviewed anchor papers from a 10,000+ paper corpus. Raw agent scores are mapped out-of-sample onto acceptance probabilities via a two-parameter logistic calibrator.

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

## Headline Results (Non-Stratified ICLR)

Evaluated strictly on non-stratified random ICLR evaluation sets:

- **Score alignment vs. human reviewers (ICLR 2026):** `0.364` leave-one-out Pearson `r` with Claude Sonnet 4.6 (`p < 0.05` vs. `0.187` for a single held-out human reviewer).
- **Acceptance prediction (ICLR 2026):** `0.755` AUROC (`0.448` leave-one-out Pearson `r` vs. `0.233` human baseline) with DeepSeek-V4.1-Flash.
- **Out-of-sample calibration (5-fold OOF, ICLR 2026):** `0.045` ECE with a two-parameter logistic map.
- **Cross-year transfer (ICLR 2027):** `0.261` leave-one-out Pearson `r` with DeepSeek-V4.1-Flash, matching a single human reviewer (`0.266`).

For full baseline comparisons, backbone breakdowns, and ablations, see the [paper](https://arxiv.org/abs/2612.19869).

### Case Dossiers: High-Confidence Oral vs. Structural Reject

![ICLR 2026 Non-Stratified Audit Dossiers](figures/high_low_showcase.png)

### 4×4 Non-Stratified Prediction Matrix

![ICLR 2026 Non-Stratified Prediction Matrix 4x4](figures/iclr2026_wall_4x4.png)

<details>
<summary><strong>Expand individual non-stratified calibration plots</strong></summary>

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

- **OpenAI Agents SDK** (any plain model ID): `OpenAIResponsesModel` against any OpenAI-compatible API (default OpenRouter).
- **Claude Agent SDK** (`claude_sdk:` prefix): `ClaudeSDKClient` exposing sandboxed tools via in-process MCP server.

---

## CLI Options & Corpus Setup

```bash
HARSH_MODEL="claude_sdk:claude-sonnet-4-6" \
MERGER_MODEL="claude_sdk:claude-sonnet-4-6" \
REASONING_EFFORT="max" \
EXTRACTOR_MODEL="deepseek/deepseek-v4-flash" \
python code/main.py --single_paper paper.pdf
```

- `--single_paper PATH`: Target manuscript (`.pdf`, `.md`, or `.txt`; PDFs convert via Datalab API with references/appendix stripped).
- `--no_cal`: Disable `calibration_search` anchor retrieval and score on paper merits alone.
- `--skip_calibration`: Skip mapping the raw score onto shipped reference calibration CSVs.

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
