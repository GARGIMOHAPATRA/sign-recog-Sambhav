"""Train & benchmark real-time ISL sequence models locally and export the winner to ONNX.

Architectures benchmarked on the exact same stratified split:
  1. ConvBiGRUAttn : Temporal Conv1D residual encoder + 2-layer Bi-GRU + Attention pooling
  2. BiLSTMAttn    : 2-layer Bi-LSTM + Attention pooling (upgraded baseline)

Standardization (mean/std) is baked inside the exported PyTorch/ONNX graph
so inference cannot suffer from scaler mismatch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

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
    OFF_FACE,
    OFF_FACE_RATIOS,
    OFF_GEOM,
    OFF_LH_LOCAL,
    OFF_LH_TORSO,
    OFF_POSE,
    OFF_PRESENCE,
    OFF_RH_LOCAL,
    OFF_RH_TORSO,
    SEQ_LEN,
)
from features import add_velocity_features, resample_sequence, trim_inactive_edges


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── Dataset & ISL-safe Augmentation ──────────────────────────────────────────
def load_all_samples(landmarks_dir: Path, min_any_hand_rate: float = 0.08):
    """Load extracted .npz sequences into RAM (float16 -> compact!)."""
    npz_files = sorted(landmarks_dir.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz landmark files found in {landmarks_dir}")

    samples: List[dict] = []
    skipped_low_hand = 0
    skipped_short = 0
    skipped_corrupt = 0

    for p in npz_files:
        try:
            d = np.load(p, allow_pickle=False)
            seq = d["seq"]
            if seq.ndim != 2 or seq.shape[1] != BASE_FEAT_DIM:
                skipped_corrupt += 1
                continue
            if seq.shape[0] < 6:
                skipped_short += 1
                continue
            lh_ok = seq[:, OFF_PRESENCE + 1] > 0.25
            rh_ok = seq[:, OFF_PRESENCE + 2] > 0.25
            any_hand_rate = float((lh_ok | rh_ok).mean())
            if any_hand_rate < min_any_hand_rate:
                skipped_low_hand += 1
                continue

            # Replace any rare NaN/Inf cleanly
            seq_f32 = np.nan_to_num(seq.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            seq_trim = trim_inactive_edges(seq_f32, pad_frames=3)
            label = str(d["label"].item() if d["label"].ndim == 0 else d["label"])
            category = str(d["category"].item() if d["category"].ndim == 0 else d["category"])
            filename = str(d["filename"].item() if d["filename"].ndim == 0 else d["filename"])

            samples.append({
                "seq": seq_trim.astype(np.float16),
                "label": label,
                "category": category,
                "filename": filename,
                "path": str(p),
            })
        except Exception:
            skipped_corrupt += 1

    print(
        f"Loaded {len(samples)} valid samples "
        f"(skipped: short={skipped_short}, low_hand={skipped_low_hand}, corrupt={skipped_corrupt})"
    )
    return samples


def augment_sequence(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply ISL-safe temporal and spatial augmentations to a base (T, 423) sequence."""
    out = seq.astype(np.float32, copy=True)
    T = out.shape[0]

    # 1. Random temporal crop (simulates slightly early/late window boundaries)
    if T > 14 and rng.random() < 0.7:
        max_cut = max(1, int(T * 0.14))
        s = int(rng.integers(0, max_cut + 1))
        e = T - int(rng.integers(0, max_cut + 1))
        if e - s >= 10:
            out = out[s:e]

    # 2. Mild non-uniform speed jitter via random resample target before final resize
    if out.shape[0] > 8 and rng.random() < 0.65:
        speed = float(rng.uniform(0.80, 1.25))
        mid_len = int(np.clip(round(out.shape[0] * speed), 10, 120))
        out = resample_sequence(out, mid_len)

    # 3. Resample to fixed SEQ_LEN
    out = resample_sequence(out, SEQ_LEN)

    # 4. Small torso-relative scale variation (simulates camera distance jitter)
    if rng.random() < 0.6:
        sc = float(rng.uniform(0.90, 1.12))
        out[:, OFF_POSE:OFF_LH_LOCAL] *= sc

    # 5. Small random frame dropout (simulates motion blur / MediaPipe flicker)
    if rng.random() < 0.45:
        n_drop = int(rng.integers(1, 4))
        drop_idx = rng.integers(0, SEQ_LEN, size=n_drop)
        for idx in drop_idx:
            if rng.random() < 0.5:
                out[idx, OFF_LH_TORSO:OFF_RH_TORSO] = 0.0
                out[idx, OFF_LH_LOCAL:OFF_RH_LOCAL] = 0.0
                out[idx, OFF_PRESENCE + 1] = 0.0
            else:
                out[idx, OFF_RH_TORSO:OFF_LH_LOCAL] = 0.0
                out[idx, OFF_RH_LOCAL:OFF_FACE] = 0.0
                out[idx, OFF_PRESENCE + 2] = 0.0

    # 6. Small Gaussian landmark jitter (improves webcam robustness)
    if rng.random() < 0.75:
        noise = rng.normal(0.0, 0.015, size=(SEQ_LEN, OFF_PRESENCE)).astype(np.float32)
        # Keep zeroed-out missing landmarks at zero
        mask = (out[:, :OFF_PRESENCE] != 0.0).astype(np.float32)
        out[:, :OFF_PRESENCE] += noise * mask

    return out


class ISLDataset(Dataset):
    def __init__(self, samples: List[dict], label_to_idx: Dict[str, int], train: bool, seed: int = 42):
        self.samples = samples
        self.label_to_idx = label_to_idx
        self.train = train
        self.base_seed = seed
        # Pre-resample validation/test samples once for speed & determinism
        self.cached = None
        if not train:
            self.cached = []
            for s in samples:
                base = resample_sequence(s["seq"].astype(np.float32), SEQ_LEN)
                feat = add_velocity_features(base)
                self.cached.append((feat, label_to_idx[s["label"]]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if not self.train:
            x, y = self.cached[idx]
            return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

        s = self.samples[idx]
        rng = np.random.default_rng()
        base = augment_sequence(s["seq"], rng)
        feat = add_velocity_features(base)
        y = self.label_to_idx[s["label"]]
        return torch.from_numpy(feat), torch.tensor(y, dtype=torch.long)


def compute_train_stats(train_samples: List[dict]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean & std on resampled training split only."""
    xs = []
    for s in train_samples:
        base = resample_sequence(s["seq"].astype(np.float32), SEQ_LEN)
        xs.append(add_velocity_features(base))
    arr = np.stack(xs, axis=0)  # (N, T, D)
    mean = arr.mean(axis=(0, 1)).astype(np.float32)
    std = arr.std(axis=(0, 1)).astype(np.float32)
    std = np.where(std < 1e-4, 1.0, std)
    return mean, std


# ── Model Architectures (with built-in standardization for clean ONNX) ──────
class AttentionPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        scores = self.attn(x).squeeze(-1)        # (B, T)
        weights = torch.softmax(scores, dim=-1)  # (B, T)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


class ConvBiGRUAttn(nn.Module):
    """Multi-scale 1D-Conv + 2-layer Bi-GRU + Attention+Max pooling."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        mean: np.ndarray,
        std: np.ndarray,
        hidden: int = 192,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.register_buffer("feat_mean", torch.from_numpy(mean).view(1, 1, -1))
        self.register_buffer("feat_std", torch.from_numpy(std).view(1, 1, -1))

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.25),
        )

        # Multi-scale temporal convolutions capture fast finger snaps & smooth arcs
        self.conv3 = nn.Conv1d(hidden, hidden // 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(hidden, hidden // 2, kernel_size=5, padding=2)
        self.conv_norm = nn.LayerNorm(hidden)
        self.conv_drop = nn.Dropout(0.2)

        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        out_dim = hidden * 2
        self.attn = AttentionPool(out_dim, hidden=128)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.feat_mean) / self.feat_std
        x = self.in_proj(x)
        xt = x.transpose(1, 2)
        c = torch.cat([F.gelu(self.conv3(xt)), F.gelu(self.conv5(xt))], dim=1).transpose(1, 2)
        x = self.conv_norm(x + self.conv_drop(c))
        h, _ = self.gru(x)
        p_attn = self.attn(h)
        p_max = h.max(dim=1).values
        return self.head(torch.cat([p_attn, p_max], dim=-1))


class BiLSTMAttn(nn.Module):
    """Upgraded 2-layer Bi-LSTM + Attention+Max pooling."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        mean: np.ndarray,
        std: np.ndarray,
        hidden: int = 192,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.register_buffer("feat_mean", torch.from_numpy(mean).view(1, 1, -1))
        self.register_buffer("feat_std", torch.from_numpy(std).view(1, 1, -1))

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.25),
        )
        self.lstm = nn.LSTM(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        out_dim = hidden * 2
        self.attn = AttentionPool(out_dim, hidden=128)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.feat_mean) / self.feat_std
        x = self.in_proj(x)
        h, _ = self.lstm(x)
        p_attn = self.attn(h)
        p_max = h.max(dim=1).values
        return self.head(torch.cat([p_attn, p_max], dim=-1))


# ── Train / Eval Loop ────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_probs, all_y = [], []
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += float(loss.item()) * len(y)
        n += len(y)
        all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        all_y.append(y.cpu().numpy())
    probs = np.concatenate(all_probs, axis=0)
    ys = np.concatenate(all_y, axis=0)
    preds = probs.argmax(axis=1)
    top1 = float((preds == ys).mean())
    top5_idx = np.argsort(-probs, axis=1)[:, :min(5, probs.shape[1])]
    top5 = float(np.mean([ys[i] in top5_idx[i] for i in range(len(ys))]))
    macro_f1 = float(f1_score(ys, preds, average="macro", zero_division=0))
    return total_loss / max(n, 1), top1, top5, macro_f1, ys, preds, probs


def train_one_model(
    arch_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    epochs: int,
    lr: float,
    device: torch.device,
):
    print(f"\n========== Training {arch_name} ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params) ==========")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.08)

    best_score = -1.0
    best_state = None
    best_metrics = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item()) * len(y)
            tr_ok += int((logits.argmax(dim=-1) == y).sum().item())
            tr_n += len(y)
        scheduler.step()

        val_loss, val_t1, val_t5, val_f1, *_ = evaluate(model, val_loader, device)
        score = 0.6 * val_t1 + 0.4 * val_f1
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {
                "epoch": epoch,
                "val_loss": val_loss,
                "val_top1": val_t1,
                "val_top5": val_t5,
                "val_macro_f1": val_f1,
            }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.time() - t0
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"tr_loss={tr_loss/max(tr_n,1):.3f} tr_acc={100*tr_ok/max(tr_n,1):.1f}% | "
                f"val_top1={100*val_t1:.1f}% val_top5={100*val_t5:.1f}% val_f1={100*val_f1:.1f}% | "
                f"{elapsed:.0f}s"
            )

    model.load_state_dict(best_state)
    return model, best_metrics, time.time() - t0


def export_onnx(model: nn.Module, out_path: Path, seq_len: int, feat_dim: int) -> float:
    """Export model to ONNX and verify numerical parity with PyTorch."""
    import onnxruntime as ort

    model.eval().cpu()
    dummy = torch.randn(1, seq_len, feat_dim, dtype=torch.float32)
    with torch.no_grad():
        pt_out = model(dummy).numpy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["landmarks"],
        output_names=["logits"],
        dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(["logits"], {"landmarks": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Benchmark CPU latency
    runs = 50
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(["logits"], {"landmarks": dummy.numpy()})
    ms_per_infer = 1000.0 * (time.perf_counter() - t0) / runs
    print(
        f"ONNX export OK: {out_path.name} ({out_path.stat().st_size/1e6:.2f} MB) | "
        f"max_diff={max_diff:.2e} | CPU latency={ms_per_infer:.2f} ms/window"
    )
    return ms_per_infer


def top_confused_pairs(ys, preds, labels, k=20):
    cm = confusion_matrix(ys, preds, labels=list(range(len(labels))))
    np.fill_diagonal(cm, 0)
    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] > 0:
                pairs.append((int(cm[i, j]), labels[i], labels[j]))
    pairs.sort(reverse=True)
    return [{"count": c, "true": t, "pred": p} for c, t, p in pairs[:k]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--landmarks-dir", type=Path, default=LANDMARKS_DIR)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--arch", choices=["both", "conv_bigru", "bilstm"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device} (torch threads={torch.get_num_threads()})")

    samples = load_all_samples(args.landmarks_dir)
    if len(samples) < 50:
        raise RuntimeError(f"Not enough samples to train: {len(samples)}")

    # Keep only classes with >= 4 samples
    counts = Counter(s["label"] for s in samples)
    kept_labels = sorted([lbl for lbl, c in counts.items() if c >= 4])
    samples = [s for s in samples if s["label"] in set(kept_labels)]
    label_to_idx = {lbl: i for i, lbl in enumerate(kept_labels)}
    num_classes = len(kept_labels)
    y_all = np.array([label_to_idx[s["label"]] for s in samples])
    print(f"Classes: {num_classes} | Samples: {len(samples)}")

    # Stratified split: 76% train / 12% val / 12% test
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.24, random_state=args.seed)
    tr_idx, tmp_idx = next(sss1.split(np.zeros(len(samples)), y_all))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=args.seed)
    val_rel, test_rel = next(sss2.split(np.zeros(len(tmp_idx)), y_all[tmp_idx]))
    val_idx = tmp_idx[val_rel]
    test_idx = tmp_idx[test_rel]

    train_samples = [samples[i] for i in tr_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]
    print(f"Split: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    # Compute normalization strictly on training split
    mean, std = compute_train_stats(train_samples)

    # Mild inverse-sqrt class weights to protect smaller classes
    tr_counts = Counter(s["label"] for s in train_samples)
    w_arr = np.array([1.0 / math.sqrt(max(tr_counts[lbl], 1)) for lbl in kept_labels], dtype=np.float32)
    w_arr /= w_arr.mean()
    class_weights = torch.from_numpy(w_arr)

    train_ds = ISLDataset(train_samples, label_to_idx, train=True, seed=args.seed)
    val_ds = ISLDataset(val_samples, label_to_idx, train=False)
    test_ds = ISLDataset(test_samples, label_to_idx, train=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    candidates = []
    if args.arch in ("both", "conv_bigru"):
        candidates.append(("ConvBiGRUAttn", ConvBiGRUAttn(MODEL_FEAT_DIM, num_classes, mean, std, hidden=args.hidden)))
    if args.arch in ("both", "bilstm"):
        candidates.append(("BiLSTMAttn", BiLSTMAttn(MODEL_FEAT_DIM, num_classes, mean, std, hidden=args.hidden)))

    results = {}
    best_arch = None
    best_model = None
    best_test_score = -1.0

    for name, mdl in candidates:
        trained_m, val_metrics, train_sec = train_one_model(
            name, mdl, train_loader, val_loader, class_weights, args.epochs, args.lr, device
        )
        t_loss, t_top1, t_top5, t_f1, ys, preds, _ = evaluate(trained_m, test_loader, device)
        print(
            f"  >> {name} TEST: top1={100*t_top1:.2f}% | top5={100*t_top5:.2f}% | "
            f"macro_f1={100*t_f1:.2f}% | train_time={train_sec:.0f}s"
        )
        results[name] = {
            "val_best": val_metrics,
            "test_top1": round(t_top1, 4),
            "test_top5": round(t_top5, 4),
            "test_macro_f1": round(t_f1, 4),
            "test_loss": round(t_loss, 4),
            "train_sec": round(train_sec, 1),
            "top_confused_pairs": top_confused_pairs(ys, preds, kept_labels, k=25),
        }
        score = 0.6 * t_top1 + 0.4 * t_f1
        if score > best_test_score:
            best_test_score = score
            best_arch = name
            best_model = trained_m
            best_ys, best_preds = ys, preds

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_model.state_dict(), MODEL_PT_PATH)
    onnx_ms = export_onnx(best_model, MODEL_ONNX_PATH, SEQ_LEN, MODEL_FEAT_DIM)

    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(kept_labels, f, indent=2, ensure_ascii=False)

    # Category map for UI grouping
    cat_map = {}
    for s in samples:
        cat_map.setdefault(s["label"], s["category"])

    meta = {
        "architecture": best_arch,
        "num_classes": num_classes,
        "seq_len": SEQ_LEN,
        "base_feat_dim": BASE_FEAT_DIM,
        "model_feat_dim": MODEL_FEAT_DIM,
        "onnx_cpu_latency_ms": round(onnx_ms, 2),
        "test_top1": results[best_arch]["test_top1"],
        "test_top5": results[best_arch]["test_top5"],
        "test_macro_f1": results[best_arch]["test_macro_f1"],
        "label_categories": cat_map,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    cls_rep = classification_report(
        best_ys, best_preds, target_names=kept_labels, output_dict=True, zero_division=0
    )
    weak_classes = sorted(
        [(lbl, cls_rep[lbl]["f1-score"], int(cls_rep[lbl]["support"])) for lbl in kept_labels],
        key=lambda x: x[1],
    )[:20]

    eval_report = {
        "winner": best_arch,
        "benchmarks": results,
        "weakest_20_classes": [{"label": l, "f1": round(f, 3), "support": s} for l, f, s in weak_classes],
    }
    with open(EVAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2, ensure_ascii=False)

    print(f"\n=== WINNER: {best_arch} ===")
    print(f"Test Top-1: {100*meta['test_top1']:.2f}% | Top-5: {100*meta['test_top5']:.2f}% | Macro-F1: {100*meta['test_macro_f1']:.2f}%")
    print(f"Saved: {MODEL_ONNX_PATH}, {LABELS_PATH}, {META_PATH}, {EVAL_REPORT_PATH}")


if __name__ == "__main__":
    main()
