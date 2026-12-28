"""Export the saved baseline ConvBiGRUAttn checkpoint to ONNX and save full eval diagnostics."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import torch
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
    ConvBiGRUAttn,
    ISLDataset,
    evaluate,
    export_onnx,
    load_all_samples,
    top_confused_pairs,
)


def main():
    samples = load_all_samples(LANDMARKS_DIR)
    counts = Counter(s["label"] for s in samples)
    kept_labels = sorted([lbl for lbl, c in counts.items() if c >= 4])
    samples = [s for s in samples if s["label"] in set(kept_labels)]
    label_to_idx = {lbl: i for i, lbl in enumerate(kept_labels)}
    num_classes = len(kept_labels)
    y_all = np.array([label_to_idx[s["label"]] for s in samples])

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.24, random_state=42)
    tr_idx, tmp_idx = next(sss1.split(np.zeros(len(samples)), y_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(sss2.split(np.zeros(len(tmp_idx)), y_all[tmp_idx]))
    val_idx = tmp_idx[val_rel]
    test_idx = tmp_idx[test_rel]

    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    # Mean/std are stored inside the checkpoint buffers!
    dummy_mean = np.zeros(MODEL_FEAT_DIM, dtype=np.float32)
    dummy_std = np.ones(MODEL_FEAT_DIM, dtype=np.float32)
    model = ConvBiGRUAttn(MODEL_FEAT_DIM, num_classes, dummy_mean, dummy_std, hidden=192)
    state = torch.load(MODEL_PT_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    device = torch.device("cpu")
    val_loader = DataLoader(ISLDataset(val_samples, label_to_idx, train=False), batch_size=64, shuffle=False)
    test_loader = DataLoader(ISLDataset(test_samples, label_to_idx, train=False), batch_size=64, shuffle=False)

    _, v_t1, v_t5, v_f1, *_ = evaluate(model, val_loader, device)
    t_loss, t_t1, t_t5, t_f1, ys, preds, _ = evaluate(model, test_loader, device)

    onnx_ms = export_onnx(model, MODEL_ONNX_PATH, SEQ_LEN, MODEL_FEAT_DIM)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(kept_labels, f, indent=2, ensure_ascii=False)

    cat_map = {}
    for s in samples:
        cat_map.setdefault(s["label"], s["category"])

    meta = {
        "architecture": "ConvBiGRUAttn",
        "num_classes": num_classes,
        "seq_len": SEQ_LEN,
        "base_feat_dim": BASE_FEAT_DIM,
        "model_feat_dim": MODEL_FEAT_DIM,
        "onnx_cpu_latency_ms": round(onnx_ms, 2),
        "val_top1": round(v_t1, 4),
        "val_top5": round(v_t5, 4),
        "val_macro_f1": round(v_f1, 4),
        "test_top1": round(t_t1, 4),
        "test_top5": round(t_t5, 4),
        "test_macro_f1": round(t_f1, 4),
        "label_categories": cat_map,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    confused = top_confused_pairs(ys, preds, kept_labels, k=25)
    cls_rep = classification_report(ys, preds, target_names=kept_labels, output_dict=True, zero_division=0)
    weak = sorted(
        [(lbl, cls_rep[lbl]["f1-score"], int(cls_rep[lbl]["support"])) for lbl in kept_labels],
        key=lambda x: x[1],
    )[:20]

    eval_report = {
        "winner": "ConvBiGRUAttn",
        "val": {"top1": round(v_t1, 4), "top5": round(v_t5, 4), "macro_f1": round(v_f1, 4)},
        "test": {"top1": round(t_t1, 4), "top5": round(t_t5, 4), "macro_f1": round(t_f1, 4), "loss": round(t_loss, 4)},
        "top_confused_pairs": confused,
        "weakest_20_classes": [{"label": l, "f1": round(f, 3), "support": s} for l, f, s in weak],
    }
    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2, ensure_ascii=False)

    print(f"\nExported baseline ConvBiGRUAttn -> {MODEL_ONNX_PATH}")
    print(f"VAL : top1={100*v_t1:.2f}% | top5={100*v_t5:.2f}% | macro_f1={100*v_f1:.2f}%")
    print(f"TEST: top1={100*t_t1:.2f}% | top5={100*t_t5:.2f}% | macro_f1={100*t_f1:.2f}%")
    print("\nTop 15 confused pairs (true -> pred):")
    for c in confused[:15]:
        print(f"  {c['count']}x  {c['true']} -> {c['pred']}")
    print("\nWeakest 15 classes:")
    for w in weak[:15]:
        print(f"  {w[0]:<22} f1={w[1]:.2f} (n={w[2]})")


if __name__ == "__main__":
    main()
