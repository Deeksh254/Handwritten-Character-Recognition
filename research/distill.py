"""Knowledge distillation: frozen BiLSTM teacher -> BiGRU student with the same CNN.

The student shares the teacher's CNN architecture (same width, so teacher and
student emit the same number of frames and the per-frame KL term is aligned
one-to-one), but the student CNN is initialized from scratch (random init); the
student does not copy the teacher's CNN weights. The scratch script records
``student_cnn_init = "scratch"`` for every run.

    loss = (1 - alpha) * CTC(student, targets) + alpha * tau^2 * KL(teacher_tau || student_tau)

on the logits of each valid frame. Alpha and tau are swept on validation CER.
The scratch student (alpha = 0) is trained in the same sweep for every seed, and
every result is reported as gap closure relative to the scratch student of the
same seed and the teacher:

    gap_closure = (scratch_CER - student_CER) / (scratch_CER - teacher_CER)

Run only after the teacher run is finished (it needs the teacher's done.json):

    python -m research.distill --teacher runs/research/iam-1m-lstm-s0 --epochs 20

After the alpha/tau sweep, rerun the best pair over several seeds:

    python -m research.distill --teacher runs/research/iam-1m-lstm-s0 \
        --alphas 0 0.5 --taus 2 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hcr.crnn import CRNN, load_crnn, parameter_split
from hcr.datasets.common import Vocabulary, collate_lines
from research.common import (
    get_device,
    peak_gpu_memory_mb,
    set_deterministic,
    write_json,
)
from research.evaluate import RunNotFinished, evaluate_model_on_loader, require_done
from research.train import _count_masked, build_dataset, make_scheduler, save_checkpoint

DISTILL_FIELDS = [
    "run_name", "teacher", "alpha", "tau", "seed", "student_cnn_init", "params", "best_val_cer",
    "val_exact_match", "best_epoch", "training_seconds", "peak_gpu_memory_mb", "gap_closure", "out_dir",
]
STUDENT_CNN_INIT = "scratch"
DEFAULT_ALPHAS = (0.0, 0.3, 0.5, 0.7)
DEFAULT_TAUS = (1.0, 2.0, 4.0)


def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      targets: torch.Tensor, input_lengths: torch.Tensor,
                      target_lengths: torch.Tensor, *, alpha: float, tau: float,
                      ctc: nn.CTCLoss) -> tuple[torch.Tensor, dict]:
    """(1 - alpha) * CTC + alpha * tau^2 * KL(teacher || student) over valid frames."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("student and teacher logits must have the same shape (same CNN frames)")
    if tau <= 0:
        raise ValueError("tau must be positive")
    device = student_logits.device
    batch, frames = student_logits.shape[:2]
    input_lengths = input_lengths.to(device).clamp(max=frames)
    target_lengths = target_lengths.to(device)
    frame_mask = torch.arange(frames, device=device)[None, :] < input_lengths[:, None]

    log_student = F.log_softmax(student_logits / tau, dim=-1)
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / tau, dim=-1)
    kl_frames = F.kl_div(log_student, teacher_probs, reduction="none").sum(dim=-1)
    kl = (kl_frames * frame_mask).sum() / frame_mask.sum().clamp_min(1)

    ctc_log_probs = student_logits.log_softmax(2).permute(1, 0, 2)
    ctc_loss = ctc(ctc_log_probs, targets.to(device), input_lengths, target_lengths)
    total = (1.0 - alpha) * ctc_loss + alpha * tau * tau * kl
    return total, {"ctc": float(ctc_loss.detach()), "kl": float(kl.detach())}


def gap_closure(scratch_cer: float, student_cer: float, teacher_cer: float) -> float | None:
    """Fraction of the scratch-to-teacher CER gap closed by the student."""
    denominator = float(scratch_cer) - float(teacher_cer)
    if denominator <= 0:
        return None
    return (float(scratch_cer) - float(student_cer)) / denominator


def compute_gap_closures(rows: list[dict], teacher_cer: float) -> list[dict]:
    """Add ``gap_closure`` to each row against the alpha=0 run of the same seed."""
    scratch_by_seed = {
        row["seed"]: row["best_val_cer"] for row in rows if float(row["alpha"]) == 0.0
    }
    for row in rows:
        scratch_cer = scratch_by_seed.get(row["seed"])
        row["gap_closure"] = (
            gap_closure(scratch_cer, row["best_val_cer"], teacher_cer)
            if scratch_cer is not None else None
        )
    return rows


def _merge_existing_results(path: Path, rows: list[dict]) -> list[dict]:
    """Keep earlier rows in the CSV and add or replace rows by run_name."""
    existing: list[dict] = []
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as stream:
            existing = list(csv.DictReader(stream))
    merged = {row["run_name"]: {key: row.get(key) for key in DISTILL_FIELDS} for row in existing}
    for row in rows:
        merged[row["run_name"]] = {key: row.get(key) for key in DISTILL_FIELDS}
    order = list(dict.fromkeys([row["run_name"] for row in existing] + [row["run_name"] for row in rows]))
    return [merged[name] for name in order]


def run_distillation(teacher: nn.Module, student: nn.Module, train_loader: DataLoader,
                     val_loader: DataLoader, *, vocab: Vocabulary, config: dict, out_dir: Path,
                     device: torch.device, epochs: int, alpha: float, tau: float,
                     lr: float = 1e-3, weight_decay: float = 1e-4, scheduler_name: str = "cosine",
                     warmup_epochs: int = 1, grad_clip: float = 5.0, verbose: bool = True) -> dict:
    """Train one student configuration; write history.json per epoch and done.json at the end."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher.to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    student.to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = make_scheduler(optimizer, scheduler_name, epochs, len(train_loader), warmup_epochs)
    onecycle = isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    started = time.time()
    history: list[dict] = []
    best_cer, best_epoch, total_masked = float("inf"), 0, 0
    history_path = out_dir / "history.json"

    for epoch in range(1, epochs + 1):
        student.train()
        epoch_start = time.time()
        totals = {"loss": 0.0, "ctc": 0.0, "kl": 0.0}
        batches = masked = seen = 0
        for batch in train_loader:
            images = batch["images"].to(device)
            targets = batch["targets"]
            target_lengths = batch["target_lengths"]
            widths = batch["widths"].tolist()
            input_lengths = [max(1, int(width) // getattr(student, "time_reduction", 4)) for width in widths]
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)
            masked += _count_masked(batch, input_lengths, target_lengths.tolist())
            loss, parts = distillation_loss(
                student_logits, teacher_logits, targets,
                torch.tensor(input_lengths, dtype=torch.long), target_lengths,
                alpha=alpha, tau=tau, ctc=ctc,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
            optimizer.step()
            if onecycle:
                scheduler.step()
            totals["loss"] += float(loss.detach())
            totals["ctc"] += parts["ctc"]
            totals["kl"] += parts["kl"]
            batches += 1
            seen += int(target_lengths.numel())
        if scheduler is not None and not onecycle:
            scheduler.step()

        validation = evaluate_model_on_loader(student, val_loader, device, vocab)
        row = {
            "epoch": epoch, "train_loss": totals["loss"] / max(1, batches),
            "ctc_loss": totals["ctc"] / max(1, batches), "kl_loss": totals["kl"] / max(1, batches),
            "val_cer": validation["cer"], "val_exact_match": validation["exact_match"],
            "lr": optimizer.param_groups[0]["lr"], "masked_train_samples": masked,
            "train_samples": seen, "epoch_seconds": round(time.time() - epoch_start, 2),
        }
        history.append(row)
        total_masked += masked
        write_json(history_path, {"history": history})
        if validation["cer"] < best_cer:
            best_cer, best_epoch = validation["cer"], epoch
            save_checkpoint(out_dir / "best.pt", student, vocab, config,
                            extra={"epoch": epoch, "val_cer": best_cer, "seed": config.get("seed"),
                                   "alpha": alpha, "tau": tau})
        if verbose:
            print(f"epoch {epoch:02d}/{epochs} | loss {row['train_loss']:.4f} "
                  f"(ctc {row['ctc_loss']:.4f}, kl {row['kl_loss']:.4f}) | val CER {validation['cer']:.4f} | "
                  f"masked {masked}/{seen} | {row['epoch_seconds']}s", flush=True)

    done = {
        "status": "done",
        "run_name": config.get("run_name", out_dir.name),
        "seed": config.get("seed"),
        "config": config,
        "alpha": alpha,
        "tau": tau,
        "parameter_split": parameter_split(student),
        "params_total": parameter_split(student)["total"],
        "vocab_size": len(vocab),
        "epochs": epochs,
        "best_val_cer": best_cer,
        "best_epoch": best_epoch,
        "masked_train_samples_total": total_masked,
        "training_seconds": round(time.time() - started, 2),
        "peak_gpu_memory_mb": peak_gpu_memory_mb(),
        "device": str(device),
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(out_dir / "done.json", done)
    return done


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--teacher", type=Path, required=True, help="finished BiLSTM run folder")
    parser.add_argument("--dataset", choices=["iam", "norhand"], default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--student-hidden", type=int, default=None)
    parser.add_argument("--student-layers", type=int, default=None)
    parser.add_argument("--cnn-width", type=float, default=None,
                        help="default: the teacher's CNN width (frames must match)")
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--taus", type=float, nargs="+", default=list(DEFAULT_TAUS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler", choices=["cosine", "onecycle", "none"], default="cosine")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="seeds for the alpha/tau loop (default: only --seed)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-val", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/research/distill"))
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        teacher_done = require_done(args.teacher)
    except RunNotFinished as error:
        raise SystemExit(f"error: {error}") from error
    teacher_cfg = teacher_done["config"]
    if teacher_cfg.get("frontend", "cnn") != "cnn" or teacher_cfg.get("rnn_type") != "lstm":
        raise SystemExit("error: the teacher must be a CNN + BiLSTM run")
    dataset_name = args.dataset or teacher_cfg["dataset"]
    manifest_path = args.manifest or teacher_cfg.get("manifest")
    height = int(teacher_cfg.get("height", 64))

    seeds = args.seeds if args.seeds else [args.seed]
    set_deterministic(seeds[0])
    device = get_device(args.device)
    teacher, classes, _teacher_model_cfg = load_crnn(args.teacher / "best.pt", "cpu")
    vocab = Vocabulary("".join(classes))
    train_ds, manifest = build_dataset(dataset_name, "train", manifest_path=manifest_path,
                                       cache_dir=args.cache_dir, height=height, augment=args.augment,
                                       seed=seeds[0], max_lines=args.max_train)
    val_ds, _ = build_dataset(dataset_name, "validation", manifest_path=manifest_path,
                              cache_dir=args.cache_dir, height=height, augment=False,
                              seed=seeds[0], max_lines=args.max_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate_lines, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_lines, num_workers=0)

    student_cfg = {
        "dataset": dataset_name, "manifest": str(manifest_path),
        "frontend": "cnn", "rnn_type": "gru",
        "hidden": args.student_hidden or teacher_cfg["hidden"],
        "layers": args.student_layers or teacher_cfg["layers"],
        "cnn_width": args.cnn_width or teacher_cfg["cnn_width"],
        "cnn_arch": teacher_cfg.get("cnn_arch", "standard"),
        "student_cnn_init": STUDENT_CNN_INIT,
        "input_height": height, "height": height, "budget": teacher_cfg.get("budget"),
        "teacher": str(args.teacher), "teacher_val_cer": teacher_done.get("best_val_cer"),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "scheduler": args.scheduler,
        "augment": bool(args.augment), "seed": seeds[0],
    }
    print(f"teacher {args.teacher.name}: val CER {teacher_done.get('best_val_cer'):.4f} | "
          f"vocab {len(vocab)} | train {len(train_ds)} / val {len(val_ds)} lines")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for seed in seeds:
        for alpha in args.alphas:
            for tau in ([1.0] if alpha == 0 else args.taus):
                name = f"{args.teacher.name}-a{alpha:g}-t{tau:g}-s{seed}"
                out_dir = args.out_dir / name
                config = {**student_cfg, "alpha": alpha, "tau": tau, "run_name": name, "seed": seed}
                set_deterministic(seed)
                # Student CNN is built from scratch (random init), never copied from the teacher.
                student = CRNN(len(vocab), hidden=config["hidden"], rnn_type="gru",
                               num_layers=config["layers"], cnn_width=config["cnn_width"],
                               cnn_arch=config["cnn_arch"], input_height=height)
                print(f"\n=== seed {seed}, alpha {alpha:g}, tau {tau:g} -> {out_dir} ===")
                done = run_distillation(teacher, student, train_loader, val_loader, vocab=vocab,
                                        config=config, out_dir=out_dir, device=device,
                                        epochs=args.epochs, alpha=alpha, tau=tau, lr=args.lr,
                                        weight_decay=args.weight_decay, scheduler_name=args.scheduler)
                rows.append({
                    "run_name": name, "teacher": args.teacher.name, "alpha": alpha, "tau": tau,
                    "seed": seed, "student_cnn_init": STUDENT_CNN_INIT,
                    "params": done["params_total"], "best_val_cer": done["best_val_cer"],
                    "best_epoch": done["best_epoch"], "training_seconds": done["training_seconds"],
                    "peak_gpu_memory_mb": done["peak_gpu_memory_mb"], "out_dir": str(out_dir),
                })

    teacher_cer = float(teacher_done.get("best_val_cer", float("nan")))
    compute_gap_closures(rows, teacher_cer)
    missing_scratch = sorted({row["seed"] for row in rows if row["gap_closure"] is None and row["alpha"] != 0})
    if missing_scratch:
        print(f"note: no alpha=0 run for seed(s) {missing_scratch}; gap closure is empty there")
    results_csv = args.out_dir / "distill_results.csv"
    merged_rows = _merge_existing_results(results_csv, rows)
    with results_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=DISTILL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged_rows)
    scratch_by_seed = {row["seed"]: row["best_val_cer"] for row in rows if row["alpha"] == 0}
    summary = {
        "teacher": args.teacher.name, "teacher_val_cer": teacher_cer,
        "scratch_val_cer": scratch_by_seed,
        "seeds": list(seeds),
        "student_cnn_init": STUDENT_CNN_INIT,
        "gap_closure_note": "relative to the alpha=0 run of the same seed",
        "student_config": {key: student_cfg[key] for key in ("hidden", "layers", "cnn_width", "cnn_arch",
                                                            "student_cnn_init")},
        "rows": rows,
    }
    write_json(args.out_dir / "distill_summary.json", summary)
    print("\n| seed | alpha | tau | val CER | gap closure |\n|---|---|---|---|---|")
    for row in rows:
        closure = "—" if row["gap_closure"] is None else f"{row['gap_closure']:.2%}"
        print(f"| {row['seed']} | {row['alpha']:g} | {row['tau']:g} | {row['best_val_cer']:.4f} | {closure} |")
    print(f"\nTeacher val CER: {teacher_cer:.4f} | results: {results_csv}")


if __name__ == "__main__":
    main()
