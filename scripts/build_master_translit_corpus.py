#!/usr/bin/env python3
"""Build the unified 1.2M+ Bengali (bengali, latin, count) master corpus & held-out eval_5k.tsv.

Sources:
  1. ai4bharat/Aksharantar (ben.zip via huggingface_hub)
  2. Google Dakshina Bengali lexicons (train -> train, test -> eval_5k)
  3. Local Lekhani data/corpus/clean/train_clean.tsv

Outputs (gitignored under data/corpus/master/):
  - master_train.tsv : bengali\tlatin\tcount  (ready for build_pragyan_model.rs)
  - eval_5k.tsv      : bengali\tlatin\tcount  (permanent leak-free held-out eval)
"""

import json
import os
import random
import tarfile
import unicodedata
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "corpus" / "master"
RAW_DIR = OUT_DIR / "raw"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)


def clean_pair(latin: str, bengali: str):
    if not latin or not bengali:
        return None
    lat = latin.strip().lower()
    bn = unicodedata.normalize("NFC", bengali.strip())
    if not (1 <= len(lat) <= 40) or not (1 <= len(bn) <= 40):
        return None
    if not lat.isascii() or not lat.replace("-", "").replace("'", "").isalpha():
        return None
    if not any("\u0980" <= c <= "\u09ff" for c in bn):
        return None
    return bn, lat


def load_aksharantar():
    from huggingface_hub import hf_hub_download

    print("[1/3] Downloading ai4bharat/Aksharantar ben.zip ...")
    zip_path = hf_hub_download(
        repo_id="ai4bharat/Aksharantar",
        filename="ben.zip",
        repo_type="dataset",
        local_dir=str(RAW_DIR),
    )
    extract_dir = RAW_DIR / "aksharantar_ben"
    if not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    counts = Counter()
    for path in sorted(extract_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix in (".json", ".jsonl"):
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    lat = obj.get("english word") or obj.get("english_word") or obj.get("roman")
                    bn = obj.get("native word") or obj.get("native_word") or obj.get("native")
                    cp = clean_pair(lat or "", bn or "")
                    if cp:
                        counts[cp] += 1
        elif path.suffix == ".tsv":
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        # Heuristic: detect which column is Bengali vs ASCII
                        a, b = parts[0], parts[1]
                        cp = clean_pair(b, a) if any("\u0980" <= c <= "\u09ff" for c in a) else clean_pair(a, b)
                        if cp:
                            counts[cp] += 1
    print(f"      Aksharantar unique pairs: {len(counts):,}")
    return counts


def load_dakshina():
    local_train = ROOT / "data" / "eval" / "bn.translit.sampled.train.tsv"
    local_test = ROOT / "data" / "eval" / "bn.translit.sampled.test.tsv"
    train_counts = Counter()
    test_counts = Counter()
    if local_train.is_file() and local_test.is_file():
        print("[2/3] Using local Google Dakshina Bengali lexicons (data/eval/) ...")
        for path, target in ((local_train, train_counts), (local_test, test_counts)):
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        cp = clean_pair(parts[1], parts[0])
                        if cp:
                            try:
                                w = int(parts[2]) if len(parts) >= 3 else 1
                            except ValueError:
                                w = 1
                            target[cp] += max(1, w)
        print(f"      Dakshina train: {len(train_counts):,} | test: {len(test_counts):,}")
        return train_counts, test_counts

    tar_path = RAW_DIR / "dakshina_dataset_v1.0.tar"
    if not tar_path.exists():
        print("[2/3] Downloading Google Dakshina dataset ...")
        url = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
        urllib.request.urlretrieve(url, tar_path)

    train_counts = Counter()
    test_counts = Counter()
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = member.name
            if name.endswith("bn/lexicons/bn.translit.sampled.train.tsv"):
                target = train_counts
            elif name.endswith("bn/lexicons/bn.translit.sampled.test.tsv"):
                target = test_counts
            else:
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            for raw_line in f:
                parts = raw_line.decode("utf-8", errors="ignore").rstrip("\n").split("\t")
                if len(parts) >= 2:
                    cp = clean_pair(parts[1], parts[0])
                    if cp:
                        try:
                            w = int(parts[2]) if len(parts) >= 3 else 1
                        except ValueError:
                            w = 1
                        target[cp] += max(1, w)
    print(f"      Dakshina train: {len(train_counts):,} | test: {len(test_counts):,}")
    return train_counts, test_counts


def load_local_clean():
    p = ROOT / "data" / "corpus" / "clean" / "train_clean.tsv"
    counts = Counter()
    if p.is_file():
        print(f"[3/3] Loading local {p.name} ...")
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    a, b = parts[0], parts[1]
                    cp = clean_pair(b, a) if any("\u0980" <= c <= "\u09ff" for c in a) else clean_pair(a, b)
                    if cp:
                        counts[cp] += 2  # light boost for curated Lekhani pairs
    print(f"      Local train_clean.tsv unique pairs: {len(counts):,}")
    return counts


def main():
    aks = load_aksharantar()
    dak_train, dak_test = load_dakshina()
    loc = load_local_clean()

    # Build permanent leak-free held-out eval_5k.tsv from Dakshina test + Aksharantar sample
    eval_items = list(dak_test.items())
    random.shuffle(eval_items)
    eval_dict = dict(eval_items[:5000])

    # Merge train (strictly excluding eval_dict pairs!)
    train = Counter()
    for src in (aks, dak_train, loc):
        for pair, c in src.items():
            if pair not in eval_dict:
                train[pair] += c

    train_path = OUT_DIR / "master_train.tsv"
    eval_path = OUT_DIR / "eval_5k.tsv"

    with train_path.open("w", encoding="utf-8") as f:
        for (bn, lat), c in train.most_common():
            f.write(f"{bn}\t{lat}\t{c}\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for (bn, lat), c in eval_dict.items():
            f.write(f"{bn}\t{lat}\t{c}\n")

    print(f"\nDONE! master_train.tsv: {len(train):,} pairs -> {train_path}")
    print(f"      eval_5k.tsv     : {len(eval_dict):,} pairs -> {eval_path}")


if __name__ == "__main__":
    main()
