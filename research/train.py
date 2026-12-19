"""Single reproducible training run for CRNN on IAM-Line."""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from hcr.crnn import CRNN, greedy_decode
from hcr.datasets.iam_dataset import IAMLineDataset, iam_collate, save_vocab
from hcr.metrics import compute_cer, compute_wer
from hcr.utils import get_device, set_seed

_DEFAULT_WORKERS = 0 if platform.system() == "Windows" else 2


@torch.no_grad()
def evaluate(model, loader, device, chars):
    model.eval()
    preds, refs = [], []
    for x, _, input_lengths, _, texts in loader:
        logits = model(x.to(device))
        batch_preds = greedy_decode(logits, chars)
        preds.extend(batch_preds)
        refs.extend(texts)
    return compute_cer(preds, refs), compute_wer(preds, refs), preds, refs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rnn", choices=["gru", "lstm", "none"], default="gru")
    p.add_argument("--hidden", type=int, default=175)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--no-cnn", action="store_true", help="Raw pixel columns ablation")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--img-height", type=int, default=32)
    p.add_argument("--max-train", type=int, default=None, help="Subset size for quick smoke tests")
    p.add_argument("--max-val", type=int, default=None)
    p.add_argument("--out-dir", default="runs/debug")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device(allow_mps=False)
    use_cnn = not args.no_cnn
    downsample = 4 if use_cnn else 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = IAMLineDataset("train", img_height=args.img_height)
    val_ds = IAMLineDataset("validation", chars=train_ds.chars, img_height=args.img_height)
    save_vocab(train_ds.chars, out_dir / "vocab.json")

    if args.max_train:
        train_ds = torch.utils.data.Subset(train_ds, range(min(args.max_train, len(train_ds))))
    if args.max_val:
        val_ds = torch.utils.data.Subset(val_ds, range(min(args.max_val, len(val_ds))))

    collate_fn = lambda b: iam_collate(b, downsample_factor=downsample)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=_DEFAULT_WORKERS)
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=_DEFAULT_WORKERS)

    chars = train_ds.dataset.chars if hasattr(train_ds, "dataset") else train_ds.chars
    model = CRNN(
        num_classes=len(chars),
        hidden=args.hidden,
        rnn_type=args.rnn,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_cnn=use_cnn,
        input_height=args.img_height,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config = {**vars(args), "use_cnn": use_cnn, "num_classes": len(chars), "params": n_params}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Model: rnn={args.rnn} cnn={use_cnn} hidden={args.hidden} | params={n_params:,} | device={device}")

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    best_cer = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, batches = 0.0, 0
        for x, targets, input_lengths, target_lengths, _ in train_loader:
            x = x.to(device)
            log_probs = model(x).log_softmax(2).permute(1, 0, 2)  # (T, B, C)
            loss = ctc(log_probs, targets.to(device), input_lengths, target_lengths)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            running_loss += loss.item()
            batches += 1

        train_loss = running_loss / max(1, batches)
        cer, wer, _, _ = evaluate(model, val_loader, device, chars)
        dt = time.time() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "val_cer": cer, "val_wer": wer, "time_s": dt})
        print(f"Epoch {epoch:02d}/{args.epochs} | loss {train_loss:.4f} | CER {cer:.4f} | WER {wer:.4f} | {dt:.1f}s")

        if cer < best_cer:
            best_cer = cer
            torch.save({"model_state": model.state_dict(), "config": config, "chars": chars}, out_dir / "best.pt")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Done. Best val CER: {best_cer:.4f} | Saved to {out_dir}")


if __name__ == "__main__":
    main()
