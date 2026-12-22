"""Train a CTC line recogniser (CNN + BiGRU/BiLSTM/linear or raw-pixel BiGRU).

Features:
* Reads the matched-budget file (``research/matched_budgets.json``) or explicit model flags.
* Seeds Python/NumPy/PyTorch/CUDA and sets deterministic cuDNN options. CPU runs are
  reproducible; CUDA CTC has no deterministic kernel, so GPU runs agree only within
  seed noise (see README).
* Cosine or OneCycle learning-rate schedule, weight decay flag, optional augmentation.
* Counts samples whose downsampled width is shorter than the transcript (CTC cannot
  align them; ``zero_infinity=True`` masks their loss).
* Writes ``history.json`` after every epoch and ``done.json`` at the end with seed,
  config, parameter split, best validation CER, training time and peak GPU memory.

Usage:
    python -m research.train --dataset iam --budget 1m --rnn gru --seed 0 --augment
    python -m research.train --dataset norhand --budget 0.5m --rnn lstm --epochs 20
"""
from __future__ import annotations

import argparse
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from hcr.crnn import CRNN, PixelCRNN, parameter_split
from hcr.datasets.common import (
    HuggingFaceLineSource,
    LineDataset,
    Vocabulary,
    collate_lines,
    manifest_vocab,
)
from hcr.datasets.iam_dataset import DEFAULT_IAM_MANIFEST, load_iam_manifest
from hcr.datasets.norhand import DEFAULT_NORHAND_MANIFEST, load_norhand_manifest
from research.common import (
    ctc_min_frames,
    get_device,
    peak_gpu_memory_mb,
    set_deterministic,
    write_json,
)
from research.evaluate import evaluate_model_on_loader, require_done
from research.parameter_matcher import load_budgets

MANIFEST_LOADERS = {
    "iam": (load_iam_manifest, DEFAULT_IAM_MANIFEST),
    "norhand": (load_norhand_manifest, DEFAULT_NORHAND_MANIFEST),
}


def build_dataset(dataset_name: str, split: str, *, manifest_path=None, cache_dir=None,
                  height: int = 64, augment: bool = False, seed: int = 0, max_lines=None,
                  source=None, rebuild: bool = False) -> tuple[LineDataset, dict]:
    """Load the cached manifest for ``dataset_name`` and build one split dataset."""
    loader, default_path = MANIFEST_LOADERS[dataset_name]
    manifest = loader(manifest_path=Path(manifest_path) if manifest_path else default_path,
                      cache_dir=cache_dir, rebuild=rebuild)
    if split not in manifest["splits"]:
        raise KeyError(f"Split {split!r} not in manifest; available: {list(manifest['splits'])}")
    records = manifest["splits"][split]
    if max_lines:
        records = records[:max_lines]
    if source is None and not all("image_path" in record for record in records):
        source = HuggingFaceLineSource(manifest["source"], split, cache_dir=cache_dir)
    vocab = manifest_vocab(manifest)
    dataset = LineDataset(records, source, vocab, height=height, augment=augment, seed=seed)
    return dataset, manifest


def resolve_model_config(args, num_classes: int) -> dict:
    """Turn CLI flags + matched budget into a model config dict."""
    rnn_key = "raw_gru" if args.no_cnn else args.rnn
    match = None
    budget_name = None
    if args.budget:
        budgets = load_budgets(args.budgets)
        by_name = {budget["name"]: budget for budget in budgets["budgets"]}
        if args.budget not in by_name:
            raise SystemExit(f"error: budget {args.budget!r} not in {args.budgets}; "
                             f"available: {sorted(by_name)}")
        budget = by_name[args.budget]
        if rnn_key not in budget["matches"]:
            raise SystemExit(f"error: budget {args.budget!r} has no {rnn_key!r} match")
        match = budget["matches"][rnn_key]
        budget_name = args.budget

    if rnn_key == "raw_gru":
        config = {
            "frontend": "pixel", "rnn_type": "gru",
            "hidden": args.hidden if args.hidden is not None else (match["hidden"] if match else 128),
            "layers": args.layers if args.layers is not None else (match["layers"] if match else 2),
            "cnn_width": 0.0, "cnn_arch": "none",
        }
    else:
        config = {
            "frontend": "cnn", "rnn_type": args.rnn,
            "hidden": args.hidden if args.hidden is not None else (match["hidden"] if match else 128),
            "layers": args.layers if args.layers is not None else (match["layers"] if match else 2),
            "cnn_width": args.cnn_width if args.cnn_width is not None
            else (match["cnn_width"] if match else 1.0),
            "cnn_arch": args.cnn_arch,
        }
    config["input_height"] = args.height
    config["budget"] = budget_name
    return config


def build_model_from_config(config: dict, num_classes: int) -> nn.Module:
    if config.get("frontend") == "pixel":
        return PixelCRNN(num_classes, hidden=config["hidden"], rnn_type=config["rnn_type"],
                         num_layers=config["layers"], input_height=config.get("input_height", 64))
    return CRNN(num_classes, hidden=config["hidden"], rnn_type=config["rnn_type"],
                num_layers=config["layers"], cnn_width=config["cnn_width"],
                cnn_arch=config.get("cnn_arch", "standard"),
                input_height=config.get("input_height", 64))


def make_scheduler(optimizer, name: str, epochs: int, steps_per_epoch: int, warmup_epochs: int = 0):
    if name == "none":
        return None
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=optimizer.param_groups[0]["lr"], epochs=epochs,
            steps_per_epoch=max(1, steps_per_epoch), pct_start=0.1,
        )
    if warmup_epochs > 0 and warmup_epochs < epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1,
                                                   total_iters=warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs,
                                                            eta_min=1e-5)
        return torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine],
                                                     milestones=[warmup_epochs])
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-5)


def save_checkpoint(path: Path, model: nn.Module, vocab: Vocabulary, config: dict, extra: dict | None = None):
    payload = {
        "model_state": model.state_dict(),
        "classes": list(vocab.chars),
        **model.config(),
        "config": config,
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _count_masked(batch: dict, input_lengths: list[int], target_lengths: list[int]) -> int:
    """Number of samples whose downsampled frames are shorter than the transcript needs."""
    masked, offset = 0, 0
    for index, length in enumerate(target_lengths):
        ids = batch["targets"][offset:offset + int(length)].tolist()
        offset += int(length)
        if input_lengths[index] < ctc_min_frames(ids):
            masked += 1
    return masked


def run_training(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, *,
                 vocab: Vocabulary, config: dict, out_dir: Path, device: torch.device,
                 epochs: int, lr: float = 1e-3, weight_decay: float = 1e-4,
                 scheduler_name: str = "cosine", warmup_epochs: int = 1,
                 grad_clip: float = 5.0, verbose: bool = True) -> dict:
    """Train ``model`` and write history.json (every epoch) and done.json at the end."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_scheduler(optimizer, scheduler_name, epochs, len(train_loader), warmup_epochs)
    onecycle = isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    history: list[dict] = []
    best_cer = float("inf")
    best_epoch = 0
    total_masked = 0
    history_path = out_dir / "history.json"

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        running_loss, batches, masked, seen = 0.0, 0, 0, 0
        for batch in train_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"]
            logits = model(images)
            input_lengths = [
                max(1, int(width) // getattr(model, "time_reduction", 4))
                for width in batch["widths"].tolist()
            ]
            masked += _count_masked(batch, input_lengths, target_lengths.tolist())
            log_probs = logits.log_softmax(2).permute(1, 0, 2)  # (T, B, C)
            loss = ctc(log_probs, targets, torch.tensor(input_lengths, dtype=torch.long),
                       target_lengths)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if onecycle:
                scheduler.step()
            running_loss += float(loss.detach())
            batches += 1
            seen += int(target_lengths.numel())
        if scheduler is not None and not onecycle:
            scheduler.step()

        validation = evaluate_model_on_loader(model, val_loader, device, vocab)
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, batches),
            "val_cer": validation["cer"],
            "val_exact_match": validation["exact_match"],
            "lr": optimizer.param_groups[0]["lr"],
            "masked_train_samples": masked,
            "train_samples": seen,
            "epoch_seconds": round(time.time() - epoch_start, 2),
        }
        history.append(row)
        total_masked += masked
        write_json(history_path, {"history": history})
        if validation["cer"] < best_cer:
            best_cer, best_epoch = validation["cer"], epoch
            save_checkpoint(out_dir / "best.pt", model, vocab, config,
                            extra={"epoch": epoch, "val_cer": best_cer, "seed": config.get("seed")})
        if verbose:
            print(f"epoch {epoch:02d}/{epochs} | loss {row['train_loss']:.4f} | "
                  f"val CER {validation['cer']:.4f} | exact {validation['exact_match']:.4f} | "
                  f"masked {masked}/{seen} | lr {row['lr']:.2e} | {row['epoch_seconds']}s", flush=True)

    done = {
        "status": "done",
        "dataset": config["dataset"],
        "seed": config["seed"],
        "config": config,
        "parameter_split": parameter_split(model),
        "params_total": parameter_split(model)["total"],
        "vocab_size": len(vocab),
        "vocab": vocab.to_dict(),
        "epochs": epochs,
        "best_val_cer": best_cer,
        "best_epoch": best_epoch,
        "masked_train_samples_total": total_masked,
        "training_seconds": round(time.time() - started, 2),
        "peak_gpu_memory_mb": peak_gpu_memory_mb(),
        "device": str(device),
        "torch_version": torch.__version__,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(out_dir / "done.json", done)
    return done


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=sorted(MANIFEST_LOADERS), default="iam")
    parser.add_argument("--manifest", type=Path, default=None, help="cached split/vocab JSON")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face cache directory")
    parser.add_argument("--rebuild-manifest", action="store_true")
    parser.add_argument("--budgets", type=Path, default=Path("research/matched_budgets.json"))
    parser.add_argument("--budget", default=None, help="budget name from matched_budgets.json, e.g. 1m")
    parser.add_argument("--rnn", choices=["gru", "lstm", "none"], default="gru")
    parser.add_argument("--no-cnn", action="store_true", help="raw-pixel BiGRU baseline")
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--cnn-width", type=float, default=None)
    parser.add_argument("--cnn-arch", choices=["standard", "depthwise"], default="standard")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--augment", action="store_true", help="enable affine/noise/stroke augmentation")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=["cosine", "onecycle", "none"], default="cosine")
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=None, help="limit training lines (debug)")
    parser.add_argument("--max-val", type=int, default=None, help="limit validation lines (debug)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--data-seed", type=int, default=None, help="seed for augmentation RNG")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    set_deterministic(args.seed)
    device = get_device(args.device)

    rnn_key = "raw_gru" if args.no_cnn else args.rnn
    run_name = args.run_name or f"{args.dataset}_{args.budget or 'custom'}_{rnn_key}_s{args.seed}"
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs/research") / run_name
    if (out_dir / "done.json").exists():
        print(f"{out_dir} already has done.json; skipping")
        return require_done(out_dir)

    train_ds, manifest = build_dataset(
        args.dataset, "train", manifest_path=args.manifest, cache_dir=args.cache_dir,
        height=args.height, augment=args.augment, seed=args.data_seed if args.data_seed is not None else args.seed,
        max_lines=args.max_train, rebuild=args.rebuild_manifest,
    )
    val_ds, _ = build_dataset(
        args.dataset, "validation", manifest_path=args.manifest, cache_dir=args.cache_dir,
        height=args.height, augment=False, seed=args.seed, max_lines=args.max_val,
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("error: empty train or validation split")

    vocab = Vocabulary(manifest_vocab(manifest).chars)
    config = resolve_model_config(args, len(vocab))
    config.update({
        "dataset": args.dataset,
        "manifest": str(args.manifest or MANIFEST_LOADERS[args.dataset][1]),
        "height": args.height,
        "augment": bool(args.augment),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
        "warmup_epochs": args.warmup_epochs,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "run_name": run_name,
        "train_lines": len(train_ds),
        "val_lines": len(val_ds),
        "deterministic": True,
        "deterministic_note": "CPU is reproducible; CUDA CTC is nondeterministic within seed noise",
        "platform": platform.platform(),
        "writer_ids": bool(manifest.get("writer_ids")),
        "split_strategy": manifest.get("split_strategy"),
    })

    model = build_model_from_config(config, len(vocab)).to(device)
    split = parameter_split(model)
    print(f"run {run_name}: {config['frontend']} {config['rnn_type']} hidden={config['hidden']} "
          f"layers={config['layers']} cnn_width={config['cnn_width']} "
          f"params={split['total']:,} ({split['cnn']:,} CNN / {split['rnn']:,} RNN / {split['fc']:,} FC)")
    print(f"train lines {len(train_ds)} | val lines {len(val_ds)} | vocab {len(vocab)} | device {device}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_lines,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_lines,
                            num_workers=0)
    done = run_training(
        model, train_loader, val_loader, vocab=vocab, config=config, out_dir=out_dir, device=device,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        scheduler_name=args.scheduler, warmup_epochs=args.warmup_epochs, grad_clip=args.grad_clip,
    )
    print(f"done: best val CER {done['best_val_cer']:.4f} at epoch {done['best_epoch']} | "
          f"{done['training_seconds']}s | peak GPU {done['peak_gpu_memory_mb']} MB | {out_dir}")


if __name__ == "__main__":
    main()
