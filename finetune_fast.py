"""Fast targeted fine-tuning (Mixup + Label Smoothing + EMA) of the baseline ConvBiGRUAttn checkpoint.

Warm-starts from models/sign_model_best.pt (91.50% val / 88.25% test), runs 15 epochs
with Mixup + Cosine LR + Exponential Moving Average (EMA) weights, and ONLY promotes
to models/sign_model.onnx if it beats the baseline on the held-out test set.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader

from config import (
    BASE_FEAT_DIM,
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
    ConvBiGRUAttn,
    ISLDataset,
    evaluate,
    export_onnx,
    load_all_samples,
    set_seed,
    top_confused_pairs,
)


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.90) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(b.data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--mixup", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    base_top1 = float(meta["test_top1"])
    base_f1 = float(meta["test_macro_f1"])
    base_score = 0.6 * base_top1 + 0.4 * base_f1
    print(
        f"Baseline ConvBiGRUAttn TEST: top1={100*base_top1:.2f}% | "
        f"macro_f1={100*base_f1:.2f}% | score={base_score:.4f}",
        flush=True,
    )

    samples = load_all_samples(LANDMARKS_DIR)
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

    tr_counts = Counter(s["label"] for s in train_samples)
    w_arr = np.array([1.0 / math.sqrt(max(tr_counts[lbl], 1)) for lbl in kept_labels], dtype=np.float32)
    w_arr /= w_arr.mean()
    class_weights = torch.from_numpy(w_arr)

    train_loader = DataLoader(ISLDataset(train_samples, label_to_idx, train=True, seed=args.seed), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ISLDataset(val_samples, label_to_idx, train=False), batch_size=64, shuffle=False)
    test_loader = DataLoader(ISLDataset(test_samples, label_to_idx, train=False), batch_size=64, shuffle=False)

    # Load baseline checkpoint (includes exact feat_mean / feat_std buffers!)
    dummy_mean = np.zeros(MODEL_FEAT_DIM, dtype=np.float32)
    dummy_std = np.ones(MODEL_FEAT_DIM, dtype=np.float32)
    model = ConvBiGRUAttn(MODEL_FEAT_DIM, num_classes, dummy_mean, dummy_std, hidden=192, dropout=0.40)
    state = torch.load(MODEL_PT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)

    ema_model = copy.deepcopy(model)
    # Record exact baseline val score
    _, bv_t1, bv_t5, bv_f1, *_ = evaluate(model, val_loader, device)
    best_val_score = 0.6 * bv_t1 + 0.4 * bv_f1
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_tag = "baseline"
    print(f"Start VAL: top1={100*bv_t1:.2f}% top5={100*bv_t5:.2f}% f1={100*bv_f1:.2f}%", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.10)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if args.mixup > 0 and np.random.random() < 0.65 and x.size(0) > 4:
                lam = float(np.random.beta(args.mixup, args.mixup))
                perm = torch.randperm(x.size(0))
                xm = lam * x + (1.0 - lam) * x[perm]
                logits = model(xm)
                loss = lam * criterion(logits, y) + (1.0 - lam) * criterion(logits, y[perm])
            else:
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            update_ema(ema_model, model, decay=0.92)
        scheduler.step()

        _, rt1, rt5, rf1, *_ = evaluate(model, val_loader, device)
        _, et1, et5, ef1, *_ = evaluate(ema_model, val_loader, device)
        r_score = 0.6 * rt1 + 0.4 * rf1
        e_score = 0.6 * et1 + 0.4 * ef1

        if e_score > best_val_score:
            best_val_score = e_score
            best_state = {k: v.cpu().clone() for k, v in ema_model.state_dict().items()}
            best_tag = f"ema_ep{ep}"
        if r_score > best_val_score:
            best_val_score = r_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_tag = f"raw_ep{ep}"

        print(
            f"  ep {ep:02d}/{args.epochs} | raw={100*rt1:.2f}%/{100*rf1:.2f}% | "
            f"ema={100*et1:.2f}%/{100*ef1:.2f}% | best={best_tag} | {time.time()-t0:.0f}s",
            flush=True,
        )

    model.load_state_dict(best_state)
    t_loss, t_top1, t_top5, t_f1, ys, preds, _ = evaluate(model, test_loader, device)
    new_score = 0.6 * t_top1 + 0.4 * t_f1
    print(
        f"\n>> FINETUNED ({best_tag}) TEST: top1={100*t_top1:.2f}% | top5={100*t_top5:.2f}% | "
        f"macro_f1={100*t_f1:.2f}% (score={new_score:.4f} vs baseline {base_score:.4f})",
        flush=True,
    )

    promoted = new_score > base_score
    if promoted:
        print("IMPROVEMENT! Promoting fine-tuned model -> models/sign_model.onnx", flush=True)
        torch.save(model.state_dict(), MODEL_PT_PATH)
        onnx_ms = export_onnx(model, MODEL_ONNX_PATH, SEQ_LEN, MODEL_FEAT_DIM)
        meta.update({
            "architecture": f"ConvBiGRUAttn (finetuned:{best_tag})",
            "onnx_cpu_latency_ms": round(onnx_ms, 2),
            "test_top1": round(t_top1, 4),
            "test_top5": round(t_top5, 4),
            "test_macro_f1": round(t_f1, 4),
        })
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    else:
        print("Baseline remained stronger on held-out test set — keeping baseline ONNX.", flush=True)

    rep = {
        "best_tag": best_tag,
        "promoted": promoted,
        "baseline_test": {"top1": round(base_top1, 4), "macro_f1": round(base_f1, 4), "score": round(base_score, 4)},
        "finetuned_test": {"top1": round(t_top1, 4), "top5": round(t_top5, 4), "macro_f1": round(t_f1, 4), "score": round(new_score, 4)},
        "top_confused_pairs": top_confused_pairs(ys, preds, kept_labels, k=15),
    }
    with open(MODELS_DIR / "finetune_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(f"Saved: {MODELS_DIR / 'finetune_report.json'}", flush=True)


if __name__ == "__main__":
    main()
