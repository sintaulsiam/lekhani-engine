#!/usr/bin/env python3
"""
Download open-license Bengali text sources from Hugging Face and export plain
line-per-utterance .txt files ready for scripts/build_gru_corpus.py.

Uses streaming mode so large datasets never exhaust disk or RAM in Colab.

Usage:
  pip install datasets
  python3 scripts/fetch_gru_sources.py --out-dir data/corpus/gru_raw --max-per-source 40000

Then build the balanced corpus & clean whole-word vocab:
  python3 scripts/build_gru_corpus.py \
    --chat data/corpus/gru_raw/chat.txt \
    --literature data/corpus/gru_raw/literature.txt \
    --wiki data/corpus/gru_raw/wiki.txt \
    --news data/corpus/gru_raw/news.txt \
    --vocab-size 4096 \
    --out-dir data/corpus/gru_clean
  python3 scripts/audit_gru_vocab.py --vocab data/corpus/gru_clean/bengali_vocab_v3.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def extract_texts(row: dict, preferred_keys: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for k in preferred_keys:
        val = row.get(k)
        if isinstance(val, str) and val.strip():
            out.append(" ".join(val.split()))
        elif isinstance(val, dict):
            # e.g. translation dicts or nested bn fields
            for sub_k in ("bn", "ben", "bengali", "text", "value"):
                sub_v = val.get(sub_k)
                if isinstance(sub_v, str) and sub_v.strip():
                    out.append(" ".join(sub_v.split()))
    return out


def fetch_source(
    load_dataset,
    bucket_name: str,
    repo_id: str,
    config: str | None,
    split: str,
    preferred_keys: tuple[str, ...],
    out_file: Path,
    max_lines: int,
) -> int:
    print(f"[{bucket_name}] Loading {repo_id} (config={config}, split={split})...")
    try:
        kwargs = {"split": split, "streaming": True}
        ds = load_dataset(repo_id, config, **kwargs) if config else load_dataset(repo_id, **kwargs)
    except Exception as exc:
        print(f"  SKIPPED {repo_id}: {exc}")
        return 0

    written = 0
    with out_file.open("a", encoding="utf-8") as f:
        try:
            for row in ds:
                if written >= max_lines:
                    break
                for text in extract_texts(row, preferred_keys):
                    if len(text) < 4:
                        continue
                    f.write(text + "\n")
                    written += 1
                    if written >= max_lines:
                        break
        except Exception as exc:
            print(f"  STOPPED early on {repo_id} after {written} lines: {exc}")
    print(f"  wrote {written} line(s) -> {out_file}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch open Bengali datasets for GRU retraining")
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus/gru_raw"))
    parser.add_argument("--max-per-source", type=int, default=40_000)
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        sys.stderr.write("Missing dependency: run `pip install datasets` first.\n")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for bucket in ("chat", "literature", "wiki", "news"):
        (args.out_dir / f"{bucket}.txt").write_text("", encoding="utf-8")

    # (bucket, repo_id, config, split, preferred_keys, limit_fraction)
    sources = [
        # Chat / conversational (45% target weight in build_gru_corpus.py)
        ("chat", "spedrox-sac/bengali_chat_conv", None, "train", ("Question", "Answer", "question", "answer"), 1.0),
        ("chat", "Sajib-006/bensyc", "binary", "train", ("text", "prompt", "response", "input", "output", "bengali"), 1.0),
        # Literature / prose (25% target weight)
        ("literature", "ai4bharat/samanantar", "bn", "train", ("tgt", "bn", "translation", "text"), 0.75),
        # Wikipedia / general knowledge (20% target weight)
        ("wiki", "ai4bharat/BPCC", "bpcc-h-wiki", "train", ("tgt", "bn", "text"), 0.6),
        # News / web (10% target weight — heavily capped to prevent news/municipal bias)
        ("news", "ai4bharat/IndicCorpV2", "indiccorp_v2", "ben_Beng", ("text", "sentence"), 0.3),
    ]

    totals: dict[str, int] = {}
    for bucket, repo_id, cfg, split, keys, frac in sources:
        limit = max(1000, int(args.max_per_source * frac))
        n = fetch_source(load_dataset, bucket, repo_id, cfg, split, keys, args.out_dir / f"{bucket}.txt", limit)
        totals[bucket] = totals.get(bucket, 0) + n

    print("\nSummary:")
    for bucket in ("chat", "literature", "wiki", "news"):
        print(f"  {bucket:<12}: {totals.get(bucket, 0):>7} lines")
    print("\nNote: gated AI4Bharat repos require `huggingface-cli login` after accepting terms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
