#!/usr/bin/env python3
"""
Leakage-Free Bengali <-> Roman (Banglish) Transliteration Dataset Builder for Lekhani.

Fixes three concrete problems found during corpus auditing:
1. Removes all train/dev/test overlap (balanced_seq2seq_train.tsv had 22 dev + 4 test leaks;
   llm_banglish_seed.tsv had 22 dev + 4 test leaks).
2. Filters synthetic keyboard-neighbor noise from combined_scaled_train.tsv (e.g. 'ingk', 'kngk',
   'ingkogulo') using Bengali-initial/script phonetic plausibility checks.
3. Optionally downloads and cleans high-quality public open-license datasets for Colab GPU
   training: ai4bharat/Aksharantar (ben), aplycaebous/BanglaTLit, SKNahin/bengali-transliteration-data,
   and Ana-04/bangla-transliteration-v1.

Usage:
  Local audit & clean:
    python3 scripts/build_clean_colab_dataset.py --out-dir data/corpus/clean

  Colab (with public HF datasets):
    python3 scripts/build_clean_colab_dataset.py --download-public --out-dir /content/clean_data
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import re
import sys
import unicodedata

BN_CHAR_RE = re.compile(r"^[\u0980-\u09FF]+$")
LATIN_ALPHA_RE = re.compile(r"^[a-z]+$")
REPEATED_CHAR_RE = re.compile(r"(.)\1{3,}")
# Consonant-initial typo clusters that do not start genuine Bengali transliterations.
BAD_INITIAL_CLUSTERS = ("kng", "tng", "dng", "png", "bngk")
# Valid Roman initial letters for common Bengali starting characters (conservative filter
# used only on noisy synthetic corpora, never on human-annotated corpora).
BN_FIRST_TO_ROMAN_PREFIXES: dict[str, tuple[str, ...]] = {
    "অ": ("a", "o", "u"),
    "আ": ("a", "o"),
    "ই": ("i", "e", "y"),
    "ঈ": ("i", "e"),
    "উ": ("u", "o", "w"),
    "ঊ": ("u", "o"),
    "ঋ": ("r", "h"),
    "এ": ("e", "a", "y"),
    "ঐ": ("o", "a", "e"),
    "ও": ("o", "w", "u"),
    "ঔ": ("o", "a"),
    "ক": ("k", "c", "q"),
    "খ": ("k", "q", "c"),
    "গ": ("g",),
    "ঘ": ("g",),
    "চ": ("c",),
    "ছ": ("c", "s"),
    "জ": ("j", "z", "g"),
    "ঝ": ("j", "z"),
    "ট": ("t",),
    "ঠ": ("t",),
    "ড": ("d",),
    "ঢ": ("d",),
    "ত": ("t",),
    "থ": ("t",),
    "দ": ("d",),
    "ধ": ("d",),
    "ন": ("n",),
    "প": ("p", "f"),
    "ফ": ("p", "f"),
    "ব": ("b", "v", "w"),
    "ভ": ("b", "v"),
    "ম": ("m",),
    "য": ("j", "z", "y"),
    "র": ("r",),
    "ল": ("l",),
    "শ": ("s", "c"),
    "ষ": ("s",),
    "স": ("s", "c"),
    "হ": ("h",),
}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip())


def load_tsv_pairs(path: pathlib.Path) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            bn = nfc(parts[0])
            rm = parts[1].strip().lower()
            try:
                cnt = int(float(parts[2].strip())) if len(parts) >= 3 else 1
            except ValueError:
                cnt = 1
            if bn and rm:
                rows.append((bn, rm, max(1, cnt)))
    return rows


def is_clean_pair(bn: str, rm: str, strict_initial: bool = False) -> tuple[bool, str]:
    if not (1 <= len(bn) <= 32) or not (1 <= len(rm) <= 36):
        return False, "length"
    if not BN_CHAR_RE.match(bn):
        return False, "non_bengali_target"
    if not LATIN_ALPHA_RE.match(rm):
        return False, "non_alpha_roman"
    if REPEATED_CHAR_RE.search(rm):
        return False, "repeated_char"
    if strict_initial and any(rm.startswith(bad) for bad in BAD_INITIAL_CLUSTERS):
        return False, "bad_initial_cluster"
    # Reject implausible extreme length mismatches (e.g. garbled truncation or merged tokens)
    if len(rm) > len(bn) * 3 + 4 or len(bn) > len(rm) * 2 + 3:
        return False, "length_ratio"
    # Drop pure synthetic keyboard-neighbor corruption on the first letter
    if strict_initial:
        allowed = BN_FIRST_TO_ROMAN_PREFIXES.get(bn[0])
        if allowed and not rm.startswith(allowed):
            return False, "initial_mismatch"
    return True, "ok"


def extract_word_pairs_from_text(bn_text: str, rm_text: str) -> list[tuple[str, str]]:
    """Extracts aligned word pairs only when token counts match cleanly."""
    bn_toks = [nfc(t.strip(".,!?;:\"'()[]{}।-—")) for t in bn_text.split()]
    rm_toks = [t.strip(".,!?;:\"'()[]{}।-—").lower() for t in rm_text.split()]
    bn_toks = [t for t in bn_toks if t]
    rm_toks = [t for t in rm_toks if t]
    if not bn_toks or len(bn_toks) != len(rm_toks):
        return []
    return list(zip(bn_toks, rm_toks))


def download_public_datasets(
    add_fn,
    audit_sources: dict[str, dict[str, int]],
    aksharantar_cap: int = 250_000,
) -> None:
    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: `datasets` package missing. Install with: pip install datasets", file=sys.stderr)
        sys.exit(1)

    # 1. ai4bharat/Aksharantar (Bengali, CC BY-SA 4.0)
    print("[HF 1/4] Loading ai4bharat/Aksharantar (ben)...", flush=True)
    try:
        ds = load_dataset("ai4bharat/Aksharantar", "ben", split="train", streaming=True)
        for i, row in enumerate(ds):
            if i >= aksharantar_cap:
                break
            bn = row.get("native word") or row.get("native_word") or ""
            rm = row.get("english word") or row.get("english_word") or ""
            if bn and rm:
                add_fn("aksharantar_ben", nfc(bn), rm.strip().lower(), 2, strict_initial=False)
        print(f"   done: {audit_sources.get('aksharantar_ben', {})}", flush=True)
    except Exception as exc:
        print(f"   WARN aksharantar_ben failed: {exc}", flush=True)

    # 2. aplycaebous/BanglaTLit (EMNLP 2024 Banglish back-transliteration)
    print("[HF 2/4] Loading aplycaebous/BanglaTLit...", flush=True)
    try:
        ds = load_dataset("aplycaebous/BanglaTLit", split="train")
        for row in ds:
            bn = row.get("bangla") or row.get("bn") or row.get("target") or ""
            rm = row.get("banglish") or row.get("roman") or row.get("input") or row.get("source") or ""
            if not bn or not rm:
                continue
            for wb, wr in extract_word_pairs_from_text(str(bn), str(rm)):
                add_fn("banglatlit", wb, wr, 3, strict_initial=False)
        print(f"   done: {audit_sources.get('banglatlit', {})}", flush=True)
    except Exception as exc:
        print(f"   WARN banglatlit failed: {exc}", flush=True)

    # 3. SKNahin/bengali-transliteration-data
    print("[HF 3/4] Loading SKNahin/bengali-transliteration-data...", flush=True)
    try:
        ds = load_dataset("SKNahin/bengali-transliteration-data", split="train")
        for row in ds:
            bn = row.get("bn") or row.get("bangla") or ""
            rm = row.get("rm") or row.get("banglish") or row.get("roman") or ""
            if not bn or not rm:
                continue
            for wb, wr in extract_word_pairs_from_text(str(bn), str(rm)):
                add_fn("sknahin_bn_translit", wb, wr, 2, strict_initial=False)
        print(f"   done: {audit_sources.get('sknahin_bn_translit', {})}", flush=True)
    except Exception as exc:
        print(f"   WARN sknahin_bn_translit failed: {exc}", flush=True)

    # 4. Ana-04/bangla-transliteration-v1
    print("[HF 4/4] Loading Ana-04/bangla-transliteration-v1...", flush=True)
    try:
        ds = load_dataset("Ana-04/bangla-transliteration-v1", split="train")
        for row in ds:
            bn = row.get("bangla") or row.get("bn") or row.get("target") or row.get("output") or ""
            rm = row.get("banglish") or row.get("roman") or row.get("input") or row.get("source") or ""
            if not bn or not rm:
                continue
            for wb, wr in extract_word_pairs_from_text(str(bn), str(rm)):
                add_fn("ana04_bn_translit", wb, wr, 2, strict_initial=False)
        print(f"   done: {audit_sources.get('ana04_bn_translit', {})}", flush=True)
    except Exception as exc:
        print(f"   WARN ana04_bn_translit failed: {exc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-free Bengali transliteration dataset.")
    parser.add_argument(
        "--engine-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to lekhani-engine repository root",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Output directory (defaults to <engine-root>/data/corpus/clean)",
    )
    parser.add_argument(
        "--download-public",
        action="store_true",
        help="Also download & clean public Hugging Face datasets (recommended on Colab)",
    )
    parser.add_argument(
        "--aksharantar-cap",
        type=int,
        default=250_000,
        help="Max streaming rows to read from ai4bharat/Aksharantar (ben)",
    )
    parser.add_argument(
        "--block-roman-keys",
        action="store_true",
        help="Also block any Latin input string appearing in dev/test (strictest zero-leakage mode)",
    )
    parser.add_argument(
        "--include-synthetic-scaled",
        action="store_true",
        help="Include strictly-filtered pairs from combined_scaled_train.tsv (disabled by default)",
    )
    args = parser.parse_args()

    engine_root = args.engine_root.resolve()
    out_dir = (args.out_dir or (engine_root / "data/corpus/clean")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_dir = engine_root / "data/eval"
    corpus_dir = engine_root / "data/corpus"

    dev_rows = load_tsv_pairs(eval_dir / "bn.translit.sampled.dev.tsv")
    test_rows = load_tsv_pairs(eval_dir / "bn.translit.sampled.test.tsv")

    blocked_pairs: set[tuple[str, str]] = {(bn, rm) for bn, rm, _ in dev_rows} | {
        (bn, rm) for bn, rm, _ in test_rows
    }
    blocked_romans: set[str] = (
        {rm for _, rm, _ in dev_rows} | {rm for _, rm, _ in test_rows}
        if args.block_roman_keys
        else set()
    )

    merged: dict[tuple[str, str], int] = {}
    audit_sources: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: collections.Counter()
    )
    drop_reasons: collections.Counter[str] = collections.Counter()

    def add_pair(source: str, bn: str, rm: str, weight: int, strict_initial: bool) -> None:
        st = audit_sources[source]
        st["seen"] += 1
        ok, reason = is_clean_pair(bn, rm, strict_initial=strict_initial)
        if not ok:
            st["dropped_invalid"] += 1
            drop_reasons[f"{source}:{reason}"] += 1
            return
        if (bn, rm) in blocked_pairs or (blocked_romans and rm in blocked_romans):
            st["dropped_leak"] += 1
            return
        prev = merged.get((bn, rm), 0)
        if prev == 0:
            st["added_unique"] += 1
        else:
            st["merged_dup"] += 1
        merged[(bn, rm)] = max(prev, weight) if source == "combined_scaled_filtered" else prev + weight

    # 1. Core human-annotated Dakshina train split (highest trust)
    for bn, rm, cnt in load_tsv_pairs(eval_dir / "bn.translit.sampled.train.tsv"):
        add_pair("dakshina_train", bn, rm, max(2, cnt * 2), strict_initial=False)

    # 2. Local curated chat seed (deduplicated strictly against dev/test)
    for bn, rm, cnt in load_tsv_pairs(corpus_dir / "llm_banglish_seed.tsv"):
        add_pair("llm_banglish_seed", bn, rm, max(3, cnt * 2), strict_initial=False)

    # 3. Local balanced_seq2seq_train.tsv (strictly deduplicated against dev/test)
    for bn, rm, cnt in load_tsv_pairs(corpus_dir / "balanced_seq2seq_train.tsv"):
        add_pair("balanced_seq2seq_train", bn, rm, cnt, strict_initial=True)

    # 4. Optional heavily filtered synthetic corpus
    if args.include_synthetic_scaled:
        for bn, rm, cnt in load_tsv_pairs(corpus_dir / "combined_scaled_train.tsv"):
            add_pair("combined_scaled_filtered", bn, rm, cnt, strict_initial=True)

    # 5. Optional public Hugging Face datasets (Colab / network runs)
    if args.download_public:
        download_public_datasets(add_pair, audit_sources, aksharantar_cap=args.aksharantar_cap)

    # Final ironclad zero-leakage assertions
    dev_pair_set = {(bn, rm) for bn, rm, _ in dev_rows}
    test_pair_set = {(bn, rm) for bn, rm, _ in test_rows}
    dev_overlap = sum(1 for k in merged if k in dev_pair_set)
    test_overlap = sum(1 for k in merged if k in test_pair_set)
    assert dev_overlap == 0, f"FATAL: {dev_overlap} dev leaks remained!"
    assert test_overlap == 0, f"FATAL: {test_overlap} test leaks remained!"

    # Write deterministic sorted clean training TSV: bn\troman\tweight
    out_tsv = out_dir / "train_clean.tsv"
    sorted_items = sorted(merged.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    with out_tsv.open("w", encoding="utf-8") as f:
        for (bn, rm), w in sorted_items:
            f.write(f"{bn}\t{rm}\t{w}\n")

    # Write clean audit manifest
    audit = {
        "total_unique_pairs": len(sorted_items),
        "unique_bengali_targets": len({bn for bn, _ in merged}),
        "unique_roman_inputs": len({rm for _, rm in merged}),
        "dev_rows_blocked": len(dev_pair_set),
        "test_rows_blocked": len(test_pair_set),
        "dev_overlap_after_clean": dev_overlap,
        "test_overlap_after_clean": test_overlap,
        "block_roman_keys": args.block_roman_keys,
        "include_synthetic_scaled": args.include_synthetic_scaled,
        "download_public": args.download_public,
        "sources": {k: dict(v) for k, v in audit_sources.items()},
        "top_drop_reasons": drop_reasons.most_common(20),
    }
    audit_path = out_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Clean dataset written: {out_tsv} ({len(sorted_items):,} unique pairs)")
    print(f"Unique BN targets: {audit['unique_bengali_targets']:,} | Unique Roman: {audit['unique_roman_inputs']:,}")
    print(f"Verified zero leakage: dev_overlap={dev_overlap}, test_overlap={test_overlap}")
    print(f"Audit manifest: {audit_path}")
    for src, st in audit["sources"].items():
        print(f"  - {src}: {st}")


if __name__ == "__main__":
    main()
