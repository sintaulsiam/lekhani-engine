#!/usr/bin/env python3
"""
Audit bengali_vocab_v2.json for potential subword fragments, non-Bengali tokens,
and dictionary mismatches before retraining bengali_gru_v2.bin.

Usage:
    python3 scripts/audit_gru_vocab.py
    python3 scripts/audit_gru_vocab.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOCAB_PATH = ROOT / "data" / "dictionaries" / "bengali_vocab_v2.json"
DICT_JSON_CANDIDATES = [
    ROOT / "data" / "dictionaries" / "dictionary.json",
    ROOT / "data" / "dictionary.json",
]

SPECIAL_TOKENS = {"<PAD>", "<UNK>", "<BOS>", "<EOS>"}


def is_bengali_word(token: str) -> bool:
    if not token:
        return False
    return all(0x0980 <= ord(ch) <= 0x09FF and not (0x09E6 <= ord(ch) <= 0x09EF) for ch in token)


def load_dictionary_words() -> set[str]:
    for cand in DICT_JSON_CANDIDATES:
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return {unicodedata.normalize("NFC", k) for k in raw.keys()}
                if isinstance(raw, list):
                    return {
                        unicodedata.normalize("NFC", item["word"] if isinstance(item, dict) else str(item))
                        for item in raw
                    }
            except Exception:
                continue
    return set()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit bengali_vocab_v2.json quality")
    parser.add_argument("--vocab", type=Path, default=VOCAB_PATH)
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    data = json.loads(args.vocab.read_text(encoding="utf-8"))
    tokens: list[str] = data.get("tokens", [])
    token_to_id: dict[str, int] = data.get("token_to_id", {})

    unique_tokens = set(tokens)
    dict_words = load_dictionary_words()

    non_nfc = []
    short_tokens = []
    non_bengali = []
    missing_from_dict = []
    suspicious_subwords = []

    for tok in tokens:
        if tok in SPECIAL_TOKENS:
            continue
        nfc = unicodedata.normalize("NFC", tok)
        if tok != nfc:
            non_nfc.append(tok)
        if not is_bengali_word(tok):
            non_bengali.append(tok)
            continue
        if len(tok) == 1:
            short_tokens.append(tok)
        # Heuristic: tokens ending in hasanta/virama or combining kar without base consonant
        if tok.endswith("\u09CD") or tok[0] in "\u09BE\u09BF\u09C0\u09C1\u09C2\u09C3\u09C7\u09C8\u09CB\u09CC":
            suspicious_subwords.append(tok)
        if dict_words and nfc not in dict_words:
            missing_from_dict.append(tok)

    mismatch_count = 0
    for idx, tok in enumerate(tokens):
        if token_to_id.get(tok) != idx:
            mismatch_count += 1

    report = {
        "vocab_path": str(args.vocab),
        "total_tokens": len(tokens),
        "unique_tokens": len(unique_tokens),
        "token_to_id_mismatches": mismatch_count,
        "non_nfc_count": len(non_nfc),
        "non_bengali_count": len(non_bengali),
        "single_char_count": len(short_tokens),
        "suspicious_subword_count": len(suspicious_subwords),
        "dict_checked": bool(dict_words),
        "missing_from_dict_count": len(missing_from_dict),
        "non_bengali_sample": non_bengali[:25],
        "suspicious_subwords_sample": suspicious_subwords[:25],
        "missing_from_dict_sample": missing_from_dict[:40],
    }

    print(f"Vocab: {args.vocab}")
    print(f"  total={len(tokens)}, unique={len(unique_tokens)}, id_mismatches={mismatch_count}")
    print(f"  non_nfc={len(non_nfc)}, non_bengali={len(non_bengali)}, single_char={len(short_tokens)}")
    print(f"  suspicious_subwords={len(suspicious_subwords)}")
    if dict_words:
        print(f"  dictionary_words={len(dict_words)}, missing_from_dict={len(missing_from_dict)}")
    else:
        print("  dictionary_words=unavailable (source JSON not found; skipping OOV check)")

    if suspicious_subwords:
        print("  sample suspicious subwords:", ", ".join(suspicious_subwords[:20]))
    if non_bengali:
        print("  sample non-bengali:", ", ".join(non_bengali[:20]))

    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
