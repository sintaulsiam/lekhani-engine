#!/usr/bin/env python3
"""
Train a compact 2-layer MicroGruModel with tied embeddings on CPU/GPU and export
directly to Lekhani's exact bincode v1.3 binary format (lekhani-neural/src/model.rs).

Default architecture (vocab=4096, emb=48, hidden=48):
  - Total binary size: ~880 KB (well under the 1.2 MB mobile budget)
  - Zero subword fragments when paired with scripts/build_gru_corpus.py output

Usage:
  ~/.venvs/lekhani-train/bin/python scripts/train_gru_v3.py \
    --train data/corpus/gru_clean/gru_train.txt \
    --val data/corpus/gru_clean/gru_val.txt \
    --vocab data/corpus/gru_clean/bengali_vocab_v3.json \
    --out data/corpus/gru_clean/bengali_gru_v3.bin \
    --epochs 8 --batch-size 128 --emb-dim 48 --hidden-dim 48
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3


class TokenSequenceDataset(Dataset):
    def __init__(self, path: Path, token_to_id: dict[str, int], max_len: int = 24):
        self.samples: list[list[int]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                words = line.strip().split()
                if len(words) < 2:
                    continue
                ids = [BOS_ID] + [token_to_id.get(w, UNK_ID) for w in words[: max_len - 2]] + [EOS_ID]
                self.samples.append(ids)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> list[int]:
        return self.samples[idx]


def collate_batch(batch: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x in batch)
    inp = torch.full((len(batch), max_len - 1), PAD_ID, dtype=torch.long)
    tgt = torch.full((len(batch), max_len - 1), PAD_ID, dtype=torch.long)
    for i, seq in enumerate(batch):
        n = len(seq) - 1
        inp[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
        tgt[i, :n] = torch.tensor(seq[1:], dtype=torch.long)
    return inp, tgt


class TiedMicroGRU(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, dropout: float = 0.15):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.08)
        with torch.no_grad():
            self.embed.weight[PAD_ID].zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.drop(self.embed(x))
        h, _ = self.gru(e)
        h = self.drop(h)
        # Tied embeddings projection: h * E^T (requires emb_dim == hidden_dim for exact match)
        return torch.matmul(h, self.embed.weight.t())


def write_vec_f32(fp, tensor: torch.Tensor) -> None:
    flat = tensor.detach().cpu().contiguous().view(-1).to(torch.float32)
    fp.write(struct.pack("<Q", flat.numel()))
    fp.write(flat.numpy().tobytes())


def export_bincode(model: TiedMicroGRU, out_path: Path) -> None:
    """Serialize exact bincode v1.3 representation of lekhani_neural::MicroGruModel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<QQQ", model.vocab_size, model.emb_dim, model.hidden_dim))
        write_vec_f32(fp, model.embed.weight)

        for layer_idx in (0, 1):
            w_ih = getattr(model.gru, f"weight_ih_l{layer_idx}")
            w_hh = getattr(model.gru, f"weight_hh_l{layer_idx}")
            b_ih = getattr(model.gru, f"bias_ih_l{layer_idx}")
            b_hh = getattr(model.gru, f"bias_hh_l{layer_idx}")

            w_ir, w_iz, w_in = torch.chunk(w_ih, 3, dim=0)
            w_hr, w_hz, w_hn = torch.chunk(w_hh, 3, dim=0)
            b_ir, b_iz, b_in = torch.chunk(b_ih, 3, dim=0)
            b_hr, b_hz, b_hn = torch.chunk(b_hh, 3, dim=0)

            in_dim = model.emb_dim if layer_idx == 0 else model.hidden_dim
            fp.write(struct.pack("<QQ", in_dim, model.hidden_dim))
            write_vec_f32(fp, w_ir)
            write_vec_f32(fp, w_hr)
            write_vec_f32(fp, b_ir + b_hr)
            write_vec_f32(fp, w_iz)
            write_vec_f32(fp, w_hz)
            write_vec_f32(fp, b_iz + b_hz)
            write_vec_f32(fp, w_in)
            write_vec_f32(fp, w_hn)
            write_vec_f32(fp, b_in)
            write_vec_f32(fp, b_hn)


@torch.no_grad()
def evaluate(model: TiedMicroGRU, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for inp, tgt in loader:
        inp, tgt = inp.to(device), tgt.to(device)
        logits = model(inp)
        loss = criterion(logits.view(-1, model.vocab_size), tgt.view(-1))
        total_loss += loss.item()
        total_batches += 1
    return total_loss / max(1, total_batches)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MicroGruModel and export bincode")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--emb-dim", type=int, default=48)
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--max-len", type=int, default=24)
    args = parser.parse_args()

    if args.emb_dim != args.hidden_dim:
        raise ValueError("emb-dim must equal hidden-dim for exact tied-embedding projection.")

    vocab_data = json.loads(args.vocab.read_text(encoding="utf-8"))
    tokens = vocab_data["tokens"]
    token_to_id = vocab_data["token_to_id"]
    vocab_size = len(tokens)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | vocab={vocab_size} | emb=hidden={args.emb_dim} | epochs={args.epochs}")

    train_ds = TokenSequenceDataset(args.train, token_to_id, args.max_len)
    val_ds = TokenSequenceDataset(args.val, token_to_id, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    print(f"Loaded {len(train_ds)} train / {len(val_ds)} val sequences")

    model = TiedMicroGRU(vocab_size, args.emb_dim, args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    best_val = float("inf")
    best_state = None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running = 0.0
        steps = 0
        for inp, tgt in train_loader:
            inp, tgt = inp.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(inp)
            loss = criterion(logits.view(-1, vocab_size), tgt.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item()
            steps += 1
        train_loss = running / max(1, steps)
        val_loss = evaluate(model, val_loader, criterion, device)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:2d}/{args.epochs} | train_loss={train_loss:.3f} | "
            f"val_loss={val_loss:.3f} (ppl={math.exp(min(val_loss, 20)):.1f}) | {dt:.1f}s",
            flush=True,
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    export_bincode(model, args.out)
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Exported best model (val_loss={best_val:.3f}) -> {args.out} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
