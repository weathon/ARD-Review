#!/usr/bin/env python3
"""Optional 10k ICLR 2026 human-review anchor retrieval CLI for the ard-review skill.

Downloads compact anchor assets (~14 MB total) on demand from Hugging Face
(`weathon/ard-review-embeddings`) into `~/.cache/ard-review-skill/`.
Supports:
  - `--mode bm25`: zero external dependencies (Python 3 standard library only)
  - `--mode vector`: dense semantic search using `BAAI/bge-small-en-v1.5` + `bge_vectors_int8.bin`
  - `--mode auto` (default): uses `vector` if `numpy` and `sentence_transformers` are installed,
    otherwise falls back to stdlib `bm25`.
"""

import argparse
import json
import math
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

DATASET_BASE = "https://huggingface.co/datasets/weathon/ard-review-embeddings/resolve/main/web"
BGE_MODEL_ID = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CACHE_DIR = Path.home() / ".cache" / "ard-review-skill"
TOKEN_RE = re.compile(r"[a-z0-9]+")


def ensure_cached(rel_path: str) -> Path:
    """Download a file from the HF dataset if not already cached locally."""
    local_path = CACHE_DIR / rel_path
    if local_path.exists() and local_path.stat().st_size > 0:
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DATASET_BASE}/{rel_path}"
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    req = urllib.request.Request(url, headers={"User-Agent": "ard-review-skill/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tmp_path.write_bytes(resp.read())
    tmp_path.replace(local_path)
    return local_path


def load_meta_and_previews() -> tuple[dict, list[str]]:
    meta = json.loads(ensure_cached("anchor_meta.json").read_text(encoding="utf-8"))
    previews = json.loads(ensure_cached("anchor_previews.json").read_text(encoding="utf-8"))
    return meta, previews


def search_bm25(query: str, previews: list[str], candidate_idxs: list[int], n: int) -> list[tuple[float, int]]:
    """Rank score-filtered anchors using pure-stdlib Okapi BM25 over preview text."""
    q_terms = TOKEN_RE.findall(query.lower())
    if not q_terms:
        return [(0.0, idx) for idx in candidate_idxs[:n]]
    q_set = set(q_terms)
    docs = []
    df: Counter[str] = Counter()
    total_len = 0
    for idx in candidate_idxs:
        toks = TOKEN_RE.findall(previews[idx].lower())
        tf = Counter(toks)
        docs.append((idx, len(toks), tf))
        total_len += len(toks)
        for term in q_set:
            if term in tf:
                df[term] += 1
    n_docs = len(docs)
    avgdl = max(1.0, total_len / max(1, n_docs))
    k1, b = 1.5, 0.75
    scored = []
    for idx, dl, tf in docs:
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
            score += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avgdl))
        scored.append((score, idx))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:n]


def search_vector(query: str, meta: dict, candidate_idxs: list[int], n: int) -> list[tuple[float, int]]:
    """Rank score-filtered anchors using BGE-small-en-v1.5 cosine similarity."""
    import numpy as np
    from sentence_transformers import SentenceTransformer

    vec_path = ensure_cached("bge_vectors_int8.bin")
    dim = int(meta["dim"])
    count = int(meta["count"])
    scale = float(meta["int8_scale"])
    mat = np.frombuffer(vec_path.read_bytes(), dtype=np.int8).reshape(count, dim)

    model = SentenceTransformer(BGE_MODEL_ID)
    q_vec = model.encode(BGE_QUERY_PREFIX + query, normalize_embeddings=True).astype(np.float32)

    cand_arr = np.asarray(candidate_idxs, dtype=np.int64)
    sims = (mat[cand_arr].astype(np.float32) @ q_vec) / scale
    top_k = min(n, len(cand_arr))
    order = np.argsort(-sims)[:top_k]
    return [(float(sims[i]), int(cand_arr[i])) for i in order]


def can_use_vector() -> bool:
    try:
        import numpy  # noqa: F401
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def cmd_search(args: argparse.Namespace) -> None:
    meta, previews = load_meta_and_previews()
    scores = meta["scores"]
    filenames = meta["filenames"]

    candidate_idxs = [
        i for i, avg in enumerate(scores)
        if avg > args.low_score and avg < args.high_score
    ]
    if not candidate_idxs:
        print("No files in that score range.")
        return

    mode = args.mode
    if mode == "auto":
        mode = "vector" if can_use_vector() else "bm25"

    if mode == "vector":
        ranked = search_vector(args.query, meta, candidate_idxs, args.n)
    else:
        ranked = search_bm25(args.query, previews, candidate_idxs, args.n)

    print(f"# Retrieval mode: {mode} | candidates in ({args.low_score}, {args.high_score}): {len(candidate_idxs)}\n")
    blocks = []
    for sim, idx in ranked:
        blocks.append(
            f"{filenames[idx]}\n"
            f"avg_score: {scores[idx]:.2f}  relevance: {sim:.4f}\n"
            f"first 1000 chars:\n{previews[idx]}\n"
        )
    print("\n---\n".join(blocks))


def cmd_read(args: argparse.Namespace) -> None:
    meta = json.loads(ensure_cached("anchor_meta.json").read_text(encoding="utf-8"))
    anchor = Path(args.anchor).name
    if not anchor.endswith(".md"):
        anchor += ".md"
    try:
        idx = meta["filenames"].index(anchor)
    except ValueError:
        print(f"ERROR: Anchor '{anchor}' not found in calibration corpus.", file=sys.stderr)
        sys.exit(1)

    shard_id = int(meta["shards"][idx])
    shard_rel = f"shards/shard_{shard_id:02d}.json"
    shard = json.loads(ensure_cached(shard_rel).read_text(encoding="utf-8"))
    text = shard.get(anchor)
    if text is None:
        print(f"ERROR: Anchor '{anchor}' missing from {shard_rel}.", file=sys.stderr)
        sys.exit(1)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search and read ICLR 2026 human-review calibration anchors.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_search = sub.add_parser("search", help="Search calibration anchors filtered by human average score.")
    p_search.add_argument("--query", required=True, help="Topic or methodology query.")
    p_search.add_argument("--low-score", type=float, default=-1.0, help="Exclusive lower bound (avg > low_score).")
    p_search.add_argument("--high-score", type=float, default=11.0, help="Exclusive upper bound (avg < high_score).")
    p_search.add_argument("--n", type=int, default=4, help="Number of anchors to return (default: 4).")
    p_search.add_argument("--mode", choices=["auto", "vector", "bm25"], default="auto", help="Retrieval mode.")
    p_search.set_defaults(func=cmd_search)

    p_read = sub.add_parser("read", help="Print the full human review text for an anchor filename.")
    p_read.add_argument("--anchor", required=True, help="Anchor filename (e.g., L5jYWeycAx.md).")
    p_read.set_defaults(func=cmd_read)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
