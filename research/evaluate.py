"""Evaluate a trained CRNN checkpoint on the held-out IAM-Line test split."""
import argparse
import json
import platform
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hcr.crnn import CRNN, greedy_decode
from hcr.datasets.iam_dataset import IAMLineDataset, iam_collate
from hcr.metrics import compute_cer, compute_wer
from hcr.utils import get_device

_DEFAULT_WORKERS = 0 if platform.system() == "Windows" else 2


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="Path to best.pt")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    device = get_device(allow_mps=False)
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    chars = ckpt["chars"]

    use_cnn = cfg.get("use_cnn", True)
    downsample = 4 if use_cnn else 1

    model = CRNN(
        num_classes=len(chars),
        hidden=cfg["hidden"],
        rnn_type=cfg["rnn"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        use_cnn=use_cnn,
        input_height=cfg.get("img_height", 32),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_ds = IAMLineDataset("test", chars=chars, img_height=cfg.get("img_height", 32))
    collate_fn = lambda b: iam_collate(b, downsample_factor=downsample)
    loader = DataLoader(test_ds, args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=_DEFAULT_WORKERS)

    preds, refs = [], []
    for x, _, _, _, texts in loader:
        logits = model(x.to(device))
        preds.extend(greedy_decode(logits, chars))
        refs.extend(texts)

    cer = compute_cer(preds, refs)
    wer = compute_wer(preds, refs)

    out_dir = ckpt_path.parent
    metrics = {"test_cer": cer, "test_wer": wer, "num_samples": len(refs)}
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "test_predictions.json").write_text(
        json.dumps([{"ref": r, "pred": p} for r, p in zip(refs, preds)], indent=2), encoding="utf-8"
    )
    print(f"Test CER: {cer:.4f} | Test WER: {wer:.4f} ({len(refs)} samples) -> {out_dir}")


if __name__ == "__main__":
    main()
