---
name: ard-review
description: >-
  Two-stage agentic academic peer review (Harsh Critic -> Merger / Area Chair)
  using isolated subagents and optional 10k human-review anchor calibration.
  Use when the user asks to peer-review, critique, or score a research paper
  (PDF, Markdown, LaTeX, or plain text).
---

# ARD-Review: Two-Stage Agentic Peer Review

Run the two-stage ARD-Review architecture by delegating **Harsh Critic** (Stage 1) and **Merger / Area Chair** (Stage 2) to two separate subagents with fresh, isolated contexts. Do not skip verification and do not fabricate acceptance probabilities.

## Inputs

1. **Paper path**: An absolute path to the manuscript (`.md`, `.txt`, `.tex`, or `.pdf`).
   - If the paper is a `.pdf` and your subagents cannot read PDFs natively, extract clean text to a temporary `.txt`/`.md` file first (stripping the `References` and `Appendix` sections when cleanly identifiable, and noting that formatting artifacts are parser issues).
2. **Scoring mode**:
   - **Default (Zero-Dependency Mode)**: Uses [references/cal_without.md](./references/cal_without.md) — no downloads or external Python packages required.
   - **Optional (10k Anchor Calibration Mode)**: Activated when the user asks for calibrated scoring / anchor comparison. Uses [references/cal_with.md](./references/cal_with.md) together with [scripts/calibration_search.py](./scripts/calibration_search.py) to retrieve real ICLR 2026 human-reviewed anchors from `weathon/ard-review-embeddings`.

---

## Workflow

### Stage 1 — Spawn Subagent 1 (`Harsh Critic`)

Launch an isolated subagent with a **fresh context** (no prior conversation conclusions). Give it the absolute paths to the paper, [references/harsh_critic.md](./references/harsh_critic.md), and [references/timeline.md](./references/timeline.md), along with these exact instructions:

1. Read [references/harsh_critic.md](./references/harsh_critic.md) and [references/timeline.md](./references/timeline.md) in full (replacing `{{CURRENT_DATE}}` with today's real ISO date `YYYY-MM-DD`).
2. Follow the **chunked progressive paper-access protocol** for `{{PAPER_ACCESS_INSTRUCTION}}`:
   - The paper is NOT provided inline. Read it from disk in sequential chunks (e.g., 150–300 lines or one section at a time), and use grep/search to locate specific equations, tables, or claims.
   - Pause and reason after each chunk — evaluate what the section claims, whether the method/evidence/argument holds up, and note concrete strengths or flaws before reading the next chunk. Do not dump the entire paper at once and review it only at the end.
   - Treat PDF extraction artifacts (broken equations, garbled tables, stripped references/appendix) as parser issues, not author flaws.
3. Return the full structured critique (`Strengths`, `Critical Issues`, `Section-by-Section Notes`, `Strengthening the Paper on Its Own Terms`, `Missing Parts and Places to Improve`, `Overall Assessment`) directly to the main agent.

Wait for Subagent 1 to finish before starting Stage 2.

---

### Stage 2 — Spawn Subagent 2 (`Merger / Area Chair`)

Launch a **second isolated subagent** with a fresh context. Provide it with:
- The absolute path to the paper,
- The full verbatim review returned by Subagent 1 (`Harsh Critic`),
- Absolute paths to [references/merger.md](./references/merger.md), [references/timeline.md](./references/timeline.md), and the selected calibration instruction:
  - Default mode: [references/cal_without.md](./references/cal_without.md)
  - Calibration mode: [references/cal_with.md](./references/cal_with.md) and [scripts/calibration_search.py](./scripts/calibration_search.py)

Instruct Subagent 2 to:

1. Read [references/merger.md](./references/merger.md), [references/timeline.md](./references/timeline.md) (substituting today's real date for `{{CURRENT_DATE}}`), and the calibration instruction file in full.
2. Follow the **direct verification protocol** for `{{PAPER_ACCESS_INSTRUCTION}}`:
   - Read the paper directly from disk and cross-check every strength and weakness raised by Subagent 1 against the actual text, equations, figures, and tables before keeping, demoting, or moving it to `Removed Points`.
   - Apply every Filtering Discipline rule, Hard Rule, Soft Rule, and Keep Rule in `merger.md` strictly.
3. Score the paper on the 0–10 ICLR scale (rounded to `.0` or `.5`):
   - **Default mode (`cal_without.md`)**: Assign the final score and `Accept` / `Reject` decision directly from the verified review and the ICLR guideline in `merger.md`.
   - **Calibration mode (`cal_with.md`)**: First compose the complete verified draft review without a score, then run iterative band bracketing and narrowing via [scripts/calibration_search.py](./scripts/calibration_search.py):
     ```bash
     # Round 1 / Round 2 anchor search within strict score bounds (low_score < avg < high_score)
     python3 <skill_dir>/scripts/calibration_search.py search \
       --query "<paper topic or methodological focus>" \
       --low-score 5.5 --high-score 7.5 --n 4

     # Read full human reviews for selected anchor papers
     python3 <skill_dir>/scripts/calibration_search.py read --anchor <filename.md>
     ```
     Include the anchor comparison summary and round-by-round bracketing required by `cal_with.md`.
4. Return the complete consolidated review in the exact Markdown structure defined in `merger.md` (`Summary`, `Strengths`, `Weaknesses` tiered by `Fatal`/`Major`/`Minor`/`Trivial`, `Nice-to-Haves`, `Removed Points`, `Novel Insights`, `Suggestions`, `Score and Decision`), ending with:
   ```text
   MY FINAL SCORE: <score>X.X</score>
   MY FINAL DECISION: <decision>Accept/Reject</decision>
   ```

---

### Stage 3 — Deliver Final Review

Present Subagent 2's consolidated review, final score, and decision cleanly to the user (without inventing or estimating acceptance probabilities). If the user requested saving the review to disk, write the consolidated Markdown to their target path.

### Fallback (Single-Agent Environments)

If the host agent cannot spawn subagents, execute Stage 1 and Stage 2 strictly in sequence in separate clear passes: first read the paper in chunks following [references/harsh_critic.md](./references/harsh_critic.md) and write the full Harsh Critic draft; then re-verify every claim against the paper following [references/merger.md](./references/merger.md) before assigning the final score.
