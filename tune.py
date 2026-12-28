"""Targeted hyperparameter tuning for the best ISL sequence model after baseline training.

Features:
  - Uses the exact same stratified split seed (42) as train.py for fair apples-to-apples comparison.
  - Selects best config strictly on validation score (0.6*val_top1 + 0.4*val_macro_f1).
  - Evaluates the winning tuned model on the held-out test set and ONLY replaces
    models/sign_model.onnx if it beats the current baseline test score.
  - Tests targeted high-impact knobs: hidden size, dropout, LR, weight decay,
    label smoothing, batch size, and optional Mixup regularization.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

from config import (
    BASE_FEAT_DIM,
    EVAL_REPORT_PATH,
    LABELS_PATH,
    LANDMARKS_DIR,
    META_PATH,
    MODEL_FEAT_DIM,
    MODEL_ONNX_PATH,
    MODEL_PT_PATH,
    MODELS_DIR,
    SEQ_LEN,
)
from train import (
    BiLSTMAttn,
    ConvBiGRUAttn,
    ISLDataset,
    compute_train_stats,
    evaluate,
    export_onnx,
    load_all_samples,
    set_seed,
    top_confused_pairs,
)


def build_model(
    arch: str,
    num_classes: int,
    mean: np.ndarray,
    std: np.ndarray,
    hidden: int,
    dropout: float,
) -> nn.Module:
    if arch == "BiLSTMAttn":
        return BiLSTMAttn(MODEL_FEAT_DIM, num_classes, mean, std, hidden=hidden, dropout=dropout)
    return ConvBiGRUAttn(MODEL_FEAT_DIM, num_classes, mean, std, hidden=hidden, dropout=dropout)


def train_trial(
    cfg: dict,
    arch: str,
    train_ds: ISLDataset,
    val_ds: ISLDataset,
    mean: np.ndarray,
    std: np.ndarray,
    num_classes: int,
    class_weights: torch.Tensor,
    device: torch.device,
    seed: int,
):
    set_seed(seed)
    tr_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    va_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = build_model(arch, num_classes, mean, std, hidden=cfg["hidden"], dropout=cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    epochs = cfg["epochs"]
    warmup = max(2, epochs // 12)

    def lr_lambda(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = float(ep - warmup) / float(max(1, epochs - warmup))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=cfg["label_smoothing"]
    )
    mixup_alpha = float(cfg.get("mixup_alpha", 0.0))

    best_score = -1.0
    best_state = None
    best_metrics = None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            if mixup_alpha > 0.0 and np.random.random() < 0.5 and x.size(0) > 4:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(x.size(0), device=device)
                xm = lam * x + (1.0 - lam) * x[perm]
                logits = model(xm)
                loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
            else:
                logits = model(x)
                loss = criterion(logits, y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        val_loss, val_t1, val_t5, val_f1, *_ = evaluate(model, va_loader, device)
        score = 0.6 * val_t1 + 0.4 * val_f1
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "epoch": ep,
                "val_loss": round(val_loss, 4),
                "val_top1": round(val_t1, 4),
                "val_top5": round(val_t5, 4),
                "val_macro_f1": round(val_f1, 4),
                "val_score": round(score, 4),
            }

        if ep % 10 == 0 or ep == epochs:
            print(
                f"    ep {ep:02d}/{epochs} | val_top1={100*val_t1:.2f}% "
                f"val_f1={100*val_f1:.2f}% | {time.time()-t0:.0f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    return model, best_metrics, round(time.time() - t0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarks-dir", type=Path, default=LANDMARKS_DIR)
    parser.add_argument("--arch", type=str, default="auto", help="auto | ConvBiGRUAttn | BiLSTMAttn")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--final-epochs", type=int, default=55)
    parser.add_argument("--screen-epochs", type=int, default=28)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Determine baseline winner & score
    baseline_meta = {}
    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as f:
            baseline_meta = json.load(f)
    arch = args.arch
    if arch == "auto":
        arch = baseline_meta.get("architecture", "ConvBiGRUAttn")
    base_top1 = float(baseline_meta.get("test_top1", 0.0))
    base_f1 = float(baseline_meta.get("test_macro_f1", 0.0))
    base_score = 0.6 * base_top1 + 0.4 * base_f1
    print(
        f"Tuning architecture: {arch} | Baseline TEST: "
        f"top1={100*base_top1:.2f}% f1={100*base_f1:.2f}% (score={base_score:.4f})",
        flush=True,
    )

    # Exact same split as train.py
    samples = load_all_samples(args.landmarks_dir)
    counts = Counter(s["label"] for s in samples)
    kept_labels = sorted([lbl for lbl, c in counts.items() if c >= 4])
    samples = [s for s in samples if s["label"] in set(kept_labels)]
    label_to_idx = {lbl: i for i, lbl in enumerate(kept_labels)}
    num_classes = len(kept_labels)
    y_all = np.array([label_to_idx[s["label"]] for s in samples])

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.24, random_state=args.seed)
    tr_idx, tmp_idx = next(sss1.split(np.zeros(len(samples)), y_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=args.seed)
    val_rel, test_rel = next(sss2.split(np.zeros(len(tmp_idx)), y_all[tmp_idx]))
    val_idx = tmp_idx[val_rel]
    test_idx = tmp_idx[test_rel]

    train_samples = [samples[i] for i in tr_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]
    mean, std = compute_train_stats(train_samples)

    tr_counts = Counter(s["label"] for s in train_samples)
    w_arr = np.array([1.0 / math.sqrt(max(tr_counts[lbl], 1)) for lbl in kept_labels], dtype=np.float32)
    w_arr /= w_arr.mean()
    class_weights = torch.from_numpy(w_arr)

    train_ds = ISLDataset(train_samples, label_to_idx, train=True, seed=args.seed)
    val_ds = ISLDataset(val_samples, label_to_idx, train=False)
    test_ds = ISLDataset(test_samples, label_to_idx, train=False)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    # 3 focused high-impact configs informed by baseline diagnostics (99.5% train vs 88.3% test):
    #   1) Higher capacity + Mixup(0.2) + stronger dropout/WD to cut overfitting gap
    #   2) Balanced capacity + smaller batch + tighter smoothing for fine fingerspelling letters
    #   3) Strong Mixup(0.3) + heavy regularization for hard confused pairs
    trials: List[dict] = [
        {"name": "h256_d35_mixup02_wd2e2", "hidden": 256, "dropout": 0.35, "lr": 1.2e-3, "weight_decay": 2.0e-2, "label_smoothing": 0.06, "batch_size": 64, "mixup_alpha": 0.20, "epochs": args.screen_epochs},
        {"name": "h192_d28_bs48_sm05",     "hidden": 192, "dropout": 0.28, "lr": 1.4e-3, "weight_decay": 1.5e-2, "label_smoothing": 0.05, "batch_size": 48, "mixup_alpha": 0.00, "epochs": args.screen_epochs},
        {"name": "h256_d42_mixup03_wd3e2", "hidden": 256, "dropout": 0.42, "lr": 1.0e-3, "weight_decay": 3.0e-2, "label_smoothing": 0.08, "batch_size": 64, "mixup_alpha": 0.30, "epochs": args.screen_epochs},
    ]

    leaderboard = []
    for i, cfg in enumerate(trials, 1):
        print(f"\n[Trial {i}/{len(trials)}] {cfg['name']} -> {cfg}", flush=True)
        _, vm, sec = train_trial(
            cfg, arch, train_ds, val_ds, mean, std, num_classes, class_weights, device, args.seed + i
        )
        leaderboard.append({"cfg": cfg, "val": vm, "train_sec": sec})
        print(f"  => Best VAL: top1={100*vm['val_top1']:.2f}% f1={100*vm['val_macro_f1']:.2f}% (ep {vm['epoch']}, {sec}s)", flush=True)

    leaderboard.sort(key=lambda r: r["val"]["val_score"], reverse=True)
    winner_cfg = dict(leaderboard[0]["cfg"])
    winner_cfg["epochs"] = args.final_epochs
    print(f"\n=== Retraining BEST tuned config for {args.final_epochs} epochs: {winner_cfg['name']} ===", flush=True)
    tuned_model, tuned_val, tuned_sec = train_trial(
        winner_cfg, arch, train_ds, val_ds, mean, std, num_classes, class_weights, device, args.seed
    )

    t_loss, t_top1, t_top5, t_f1, ys, preds, _ = evaluate(tuned_model, test_loader, device)
    tuned_score = 0.6 * t_top1 + 0.4 * t_f1
    print(
        f"\n>> TUNED TEST: top1={100*t_top1:.2f}% | top5={100*t_top5:.2f}% | "
        f"macro_f1={100*t_f1:.2f}% (score={tuned_score:.4f} vs baseline {base_score:.4f})",
        flush=True,
    )

    promoted = tuned_score > base_score
    if promoted:
        print("Tuned model BEAT baseline! Exporting new models/sign_model.onnx ...", flush=True)
        torch.save(tuned_model.state_dict(), MODEL_PT_PATH)
        onnx_ms = export_onnx(tuned_model, MODEL_ONNX_PATH, SEQ_LEN, MODEL_FEAT_DIM)
        baseline_meta.update({
            "architecture": f"{arch} (tuned:{winner_cfg['name']})",
            "onnx_cpu_latency_ms": round(onnx_ms, 2),
            "test_top1": round(t_top1, 4),
            "test_top5": round(t_top5, 4),
            "test_macro_f1": round(t_f1, 4),
            "tuned_config": winner_cfg,
        })
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(baseline_meta, f, indent=2, ensure_ascii=False)
    else:
        print("Baseline remained slightly better on test split — keeping existing ONNX model.", flush=True)

    cls_rep = classification_report(ys, preds, target_names=kept_labels, output_dict=True, zero_division=0)
    weak = sorted(
        [(lbl, cls_rep[lbl]["f1-score"], int(cls_rep[lbl]["support"])) for lbl in kept_labels],
        key=lambda x: x[1],
    )[:20]

    report = {
        "architecture": arch,
        "baseline_score": round(base_score, 4),
        "baseline_top1": round(base_top1, 4),
        "baseline_macro_f1": round(base_f1, 4),
        "screening_leaderboard": leaderboard,
        "final_tuned_config": winner_cfg,
        "final_tuned_val": tuned_val,
        "final_tuned_test": {
            "top1": round(t_top1, 4),
            "top5": round(t_top5, 4),
            "macro_f1": round(t_f1, 4),
            "loss": round(t_loss, 4),
            "score": round(tuned_score, 4),
            "train_sec": tuned_sec,
        },
        "promoted_to_onnx": promoted,
        "top_confused_pairs": top_confused_pairs(ys, preds, kept_labels, k=25),
        "weakest_20_classes": [{"label": l, "f1": round(f, 3), "support": s} for l, f, s in weak],
    }
    out_rep = MODELS_DIR / "tuning_report.json"
    with open(out_rep, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved tuning report: {out_rep}", flush=True)


if __name__ == "__main__":
    main()
