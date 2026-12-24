#!/usr/bin/env python3
"""
Build a balanced, whole-word conversational Bengali corpus & clean vocabulary for
retraining bengali_gru_v2.bin (distinct from the Seq2Seq transliteration builder
in scripts/build_clean_colab_dataset.py).

Domain targets (when multiple domain files are supplied):
  - 45% conversational Bengali (chat, Q&A, informal verbs)
  - 25% literature / essays / general prose
  - 20% encyclopedia / general knowledge
  - 10% news

Strictly enforces:
  - Canonical NFC Bengali whole-word tokens (no bare vowel signs, virama, or suffix fragments)
  - Drops digits-only lines, URLs, @mentions, and English-heavy lines
  - Compatible `tokens` + `token_to_id` JSON format for MicroGruModel (docs/MODEL_FORMAT.md)

Usage:
  python3 scripts/build_gru_corpus.py \
    --chat data/corpus/chat.txt \
    --literature data/corpus/lit.txt \
    --wiki data/corpus/wiki.txt \
    --news data/corpus/news.txt \
    --vocab-size 4096 \
    --out-dir data/corpus/gru_clean
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import unicodedata
from pathlib import Path

SPECIAL_TOKENS = ["<pad>", "<unk>", "<s>", "</s>"]
DOMAIN_WEIGHTS = {
    "chat": 0.45,
    "literature": 0.25,
    "wiki": 0.20,
    "news": 0.10,
}

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"[@#]\w+")
BENGALI_TOKEN_RE = re.compile(r"[\u0980-\u09E5\u09F0-\u09FF]+")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
LEADING_KAR_SET = set("\u09BE\u09BF\u09C0\u09C1\u09C2\u09C3\u09C7\u09C8\u09CB\u09CC\u09CD")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text.strip())


def is_clean_whole_word(tok: str) -> bool:
    if len(tok) < 2 or len(tok) > 24:
        return False
    if tok[0] in LEADING_KAR_SET or tok.endswith("\u09CD"):
        return False
    return all(0x0980 <= ord(ch) <= 0x09FF and not (0x09E6 <= ord(ch) <= 0x09EF) for ch in tok)


def clean_lines(path: Path | None) -> list[list[str]]:
    if path is None or not path.is_file():
        return []
    out: list[list[str]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = nfc(URL_RE.sub(" ", MENTION_RE.sub(" ", raw)))
            if len(line) < 6:
                continue
            ascii_count = len(ASCII_LETTER_RE.findall(line))
            if ascii_count > len(line) * 0.15:
                continue
            words = [w for w in BENGALI_TOKEN_RE.findall(line) if is_clean_whole_word(w)]
            if len(words) >= 3:
                out.append(words)
    return out


def sample_weighted(domains: dict[str, list[list[str]]], total_target: int, rng: random.Random) -> list[list[str]]:
    present = {k: v for k, v in domains.items() if v}
    if not present:
        return []
    weight_sum = sum(DOMAIN_WEIGHTS[k] for k in present)
    combined: list[list[str]] = []
    for name, lines in present.items():
        quota = max(1, int(round(total_target * (DOMAIN_WEIGHTS[name] / weight_sum))))
        if len(lines) >= quota:
            combined.extend(rng.sample(lines, quota))
        else:
            combined.extend(lines)
            # Upsample modestly (at most 2x) to honor conversational weighting
            extra = min(quota - len(lines), len(lines))
            if extra > 0:
                combined.extend(rng.choices(lines, k=extra))
    rng.shuffle(combined)
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description="Build balanced conversational Bengali GRU corpus")
    parser.add_argument("--chat", type=Path, default=None)
    parser.add_argument("--literature", type=Path, default=None)
    parser.add_argument("--wiki", type=Path, default=None)
    parser.add_argument("--news", type=Path, default=None)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--target-lines", type=int, default=100_000)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus/gru_clean"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    domains = {
        "chat": clean_lines(args.chat),
        "literature": clean_lines(args.literature),
        "wiki": clean_lines(args.wiki),
        "news": clean_lines(args.news),
    }

    for k, lines in domains.items():
        print(f"Loaded {k:<10}: {len(lines):>7} clean lines")

    combined = sample_weighted(domains, args.target_lines, rng)
    if not combined:
        print("No input lines found. Provide at least one domain file (--chat/--literature/--wiki/--news).")
        return 1

    split_idx = max(1, int(len(combined) * (1.0 - args.val_ratio)))
    train_lines = combined[:split_idx]
    val_lines = combined[split_idx:]

    freq: collections.Counter[str] = collections.Counter()
    for words in train_lines:
        freq.update(words)

    max_words = max(16, args.vocab_size - len(SPECIAL_TOKENS))
    vocab_words = [w for w, _ in freq.most_common(max_words)]
    tokens = SPECIAL_TOKENS + vocab_words
    token_to_id = {tok: idx for idx, tok in enumerate(tokens)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = args.out_dir / "bengali_vocab_v3.json"
    train_path = args.out_dir / "gru_train.txt"
    val_path = args.out_dir / "gru_val.txt"

    vocab_path.write_text(
        json.dumps({"tokens": tokens, "token_to_id": token_to_id}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    train_path.write_text("\n".join(" ".join(w) for w in train_lines) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(" ".join(w) for w in val_lines) + "\n", encoding="utf-8")

    print(f"Wrote {len(tokens)} clean whole-word tokens -> {vocab_path}")
    print(f"Wrote {len(train_lines)} train / {len(val_lines)} val lines -> {args.out_dir}")
    print("Verify with: python3 scripts/audit_gru_vocab.py --vocab", vocab_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
