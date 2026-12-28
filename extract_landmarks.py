"""High-speed resumable Google Drive download + 12-core MediaPipe Holistic extractor.

Pipeline design:
  - Producer threads download raw videos directly from Google Drive using the manifest
    produced by download_drive.py (with virus-scan confirm & retry handling).
  - A ProcessPoolExecutor(max_workers=12) extracts normalized 423-dim Holistic features
    (upper-body pose + torso-relative hands + palm-local handshape + expressive face
    landmarks + expression ratios + geometric distances + presence flags).
  - Short MediaPipe dropouts are linearly interpolated instead of zero-filled.
  - Each sequence is saved compactly as float16 compressed .npz under data/landmarks/.
  - Fully resumable: rerunning skips videos whose .npz already exists.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from tqdm import tqdm

from config import (
    CPU_WORKERS,
    DATA_DIR,
    LANDMARKS_DIR,
    MANIFEST_PATH,
    MAX_FRAMES_PER_CLIP,
    MAX_FRAME_WIDTH,
    MP_MIN_DET_CONF,
    MP_MIN_TRACK_CONF,
    MP_MODEL_COMPLEXITY,
    OFF_PRESENCE,
    RAW_VIDEOS_DIR,
    TARGET_SAMPLE_FPS,
)
from features import NormalizationState, extract_frame_features, interpolate_short_gaps

# ── Worker-local MediaPipe instance (initialized once per CPU process) ───────
_WORKER_HOLISTIC = None


def _init_worker(complexity: int, min_det: float, min_track: float) -> None:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["GLOG_minloglevel"] = "3"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)

    import mediapipe as mp

    global _WORKER_HOLISTIC
    _WORKER_HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,
        model_complexity=complexity,
        smooth_landmarks=True,
        refine_face_landmarks=False,  # 468 mesh is faster & covers all brow/eye/lip/head markers
        min_detection_confidence=min_det,
        min_tracking_confidence=min_track,
    )


def _safe_slug(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", name.strip()).strip("._") or "unnamed"


def landmark_path_for(item: dict) -> Path:
    cat_slug = _safe_slug(item["category"])
    lbl_slug = _safe_slug(item["label"])
    stem = _safe_slug(Path(item["filename"]).stem)
    # Append short file_id hash to avoid collisions when two clips share the same filename
    short_id = item["file_id"][:6]
    return LANDMARKS_DIR / f"{cat_slug}__{lbl_slug}" / f"{stem}__{short_id}.npz"


def raw_path_for(item: dict) -> Path:
    legacy = RAW_VIDEOS_DIR / item["rel_path"]
    if legacy.exists():
        return legacy
    p = Path(item["rel_path"])
    return RAW_VIDEOS_DIR / p.parent / f"{p.stem}__{item['file_id'][:6]}{p.suffix}"


def extract_single_video(
    task: Tuple[str, str, dict, bool]
) -> dict:
    """Extract Holistic landmarks from one local video file inside a worker process."""
    video_path_str, out_path_str, item, delete_raw = task
    video_path = Path(video_path_str)
    out_path = Path(out_path_str)

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"status": "error", "error": "cannot_open", "item": item}

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 1.0 or src_fps > 240.0:
            src_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        # Exact fractional stepping to sample ~TARGET_SAMPLE_FPS without rounding 12fps down to 10fps
        stride = max(1.0, src_fps / TARGET_SAMPLE_FPS)
        if total_frames > 0 and (total_frames / stride) > MAX_FRAMES_PER_CLIP:
            stride = max(stride, total_frames / MAX_FRAMES_PER_CLIP)

        global _WORKER_HOLISTIC
        if _WORKER_HOLISTIC is None:
            _init_worker(MP_MODEL_COMPLEXITY, MP_MIN_DET_CONF, MP_MIN_TRACK_CONF)

        state = NormalizationState()
        frames_feat: List[np.ndarray] = []
        raw_idx = 0
        next_sample = 0.0

        while len(frames_feat) < MAX_FRAMES_PER_CLIP:
            if raw_idx < int(next_sample):
                if not cap.grab():
                    break
                raw_idx += 1
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                break
            raw_idx += 1
            next_sample += stride

            h, w = frame.shape[:2]
            if w > MAX_FRAME_WIDTH:
                new_h = max(2, int(round(h * (MAX_FRAME_WIDTH / w))))
                frame = cv2.resize(frame, (MAX_FRAME_WIDTH, new_h), interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = _WORKER_HOLISTIC.process(rgb)
            feat = extract_frame_features(results, state)
            frames_feat.append(feat)

        cap.release()

        if len(frames_feat) < 4:
            if delete_raw and video_path.exists():
                video_path.unlink(missing_ok=True)
            return {"status": "too_short", "frames": len(frames_feat), "item": item}

        seq = np.stack(frames_feat, axis=0).astype(np.float32)

        # Raw detection rates before interpolation
        pose_rate = float((seq[:, OFF_PRESENCE + 0] > 0.25).mean())
        lh_rate = float((seq[:, OFF_PRESENCE + 1] > 0.25).mean())
        rh_rate = float((seq[:, OFF_PRESENCE + 2] > 0.25).mean())
        face_rate = float((seq[:, OFF_PRESENCE + 3] > 0.25).mean())

        # Bridge short MediaPipe dropouts linearly
        seq = interpolate_short_gaps(seq)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_path,
            seq=seq.astype(np.float16),
            fps=np.float32(src_fps / stride),
            raw_frames=np.int32(raw_idx),
            pose_rate=np.float32(pose_rate),
            lh_rate=np.float32(lh_rate),
            rh_rate=np.float32(rh_rate),
            face_rate=np.float32(face_rate),
            category=item["category"],
            label=item["label"],
            file_id=item["file_id"],
            filename=item["filename"],
        )
        os.replace(tmp_path, out_path)

        if delete_raw and video_path.exists():
            video_path.unlink(missing_ok=True)

        return {
            "status": "ok",
            "frames": int(seq.shape[0]),
            "pose_rate": pose_rate,
            "lh_rate": lh_rate,
            "rh_rate": rh_rate,
            "face_rate": face_rate,
            "any_hand_rate": float(((seq[:, OFF_PRESENCE + 1] > 0.25) | (seq[:, OFF_PRESENCE + 2] > 0.25)).mean()),
            "item": item,
        }
    except Exception as e:
        return {"status": "error", "error": repr(e), "item": item}


# ── Google Drive direct downloader ───────────────────────────────────────────
_THREAD_LOCAL = threading.local()
_DL_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update(_DL_HEADERS)
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def download_drive_file(file_id: str, dest: Path, retries: int = 4) -> Tuple[bool, str]:
    """Download one file from public Google Drive with confirm-token & gdown fallback."""
    if dest.exists() and dest.stat().st_size > 4096:
        return True, "cached"

    dest.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name prevents collision if two Drive file_ids share the same filename
    tmp = dest.with_name(f"{dest.name}.{file_id[:8]}.part")

    urls = [
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
        f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t",
    ]
    session = _get_session()
    last_err = "unknown"

    def _safe_replace(src: Path, dst: Path) -> None:
        for i in range(6):
            try:
                os.replace(src, dst)
                return
            except PermissionError:
                if dst.exists() and dst.stat().st_size > 4096:
                    # Another worker/duplicate already completed dst
                    try:
                        src.unlink(missing_ok=True)
                    except OSError:
                        pass
                    return
                if i == 5:
                    raise
                time.sleep(0.4 * (i + 1))

    def _safe_unlink(p: Path) -> None:
        for i in range(4):
            try:
                p.unlink(missing_ok=True)
                return
            except OSError:
                time.sleep(0.25 * (i + 1))

    for attempt in range(retries):
        url = urls[attempt % len(urls)]
        try:
            with session.get(url, stream=True, timeout=(15, 60)) as r:
                if r.status_code == 429 or r.status_code >= 500:
                    last_err = f"http_{r.status_code}"
                    time.sleep(2.0 * (attempt + 1))
                    continue
                r.raise_for_status()
                ctype = (r.headers.get("Content-Type") or "").lower()
                if "text/html" in ctype:
                    # Sometimes Drive serves a confirm/quota HTML page
                    text = r.text[:4000]
                    if "quota" in text.lower() or "too many" in text.lower():
                        last_err = "quota_exceeded"
                        time.sleep(3.0 * (attempt + 1))
                        continue
                    # Extract confirm/uuid token if present
                    m = re.search(r'name="uuid"\s+value="([^"]+)"', text)
                    if m:
                        uuid_val = m.group(1)
                        url2 = (
                            f"https://drive.usercontent.google.com/download"
                            f"?id={file_id}&export=download&confirm=t&uuid={uuid_val}"
                        )
                        with session.get(url2, stream=True, timeout=(15, 60)) as r2:
                            r2.raise_for_status()
                            with open(tmp, "wb") as f:
                                for chunk in r2.iter_content(chunk_size=131072):
                                    if chunk:
                                        f.write(chunk)
                    else:
                        last_err = "html_response"
                        time.sleep(1.5 * (attempt + 1))
                        continue
                else:
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(chunk_size=131072):
                            if chunk:
                                f.write(chunk)

            if tmp.exists() and tmp.stat().st_size > 2048:
                _safe_replace(tmp, dest)
                return True, "downloaded"
            last_err = "empty_file"
            _safe_unlink(tmp)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            _safe_unlink(tmp)
            time.sleep(1.5 * (attempt + 1))

    return False, last_err


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path.drive or str(path)).free / (1024 ** 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--workers", type=int, default=CPU_WORKERS)
    parser.add_argument("--dl-threads", type=int, default=8)
    parser.add_argument("--complexity", type=int, default=MP_MODEL_COMPLEXITY)
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick testing")
    parser.add_argument("--exclude-categories", nargs="*", default=[])
    parser.add_argument("--delete-after-extract", action="store_true",
                        help="Delete each raw video immediately after .npz is saved (saves disk space)")
    parser.add_argument("--auto-cleanup-below-gb", type=float, default=10.0,
                        help="Auto-delete raw video after extraction if free disk drops below this GB")
    args = parser.parse_args()

    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest: List[dict] = json.load(f)

    if args.exclude_categories:
        excl = set(args.exclude_categories)
        manifest = [m for m in manifest if m["category"] not in excl]

    # Filter already extracted videos for seamless resume
    pending = []
    skipped = 0
    for item in manifest:
        out_p = landmark_path_for(item)
        if out_p.exists() and out_p.stat().st_size > 128:
            skipped += 1
        else:
            pending.append(item)

    if args.limit > 0:
        pending = pending[:args.limit]

    print(
        f"Manifest: {len(manifest)} videos | Already extracted: {skipped} | "
        f"Pending: {len(pending)} | CPU workers: {args.workers} | DL threads: {args.dl_threads} | "
        f"Free disk: {free_gb(DATA_DIR):.1f} GB"
    )
    if not pending:
        print("Nothing left to extract!")
        return

    LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    dl_errors: List[dict] = []
    ext_errors: List[dict] = []
    qual_sums = defaultdict(float)
    qual_count = 0

    t0 = time.time()
    max_inflight_dl = max(args.dl_threads * 3, 24)
    max_inflight_ext = max(args.workers * 3, 36)

    pbar = tqdm(total=len(pending), desc="Download+Extract", unit="vid")

    with ThreadPoolExecutor(max_workers=args.dl_threads) as dl_pool, \
         ProcessPoolExecutor(
             max_workers=args.workers,
             initializer=_init_worker,
             initargs=(args.complexity, MP_MIN_DET_CONF, MP_MIN_TRACK_CONF),
         ) as ext_pool:

        item_iter = iter(pending)
        dl_futs: Dict = {}
        ext_futs: Dict = {}
        exhausted = False

        def _submit_more_dl():
            nonlocal exhausted
            while not exhausted and len(dl_futs) < max_inflight_dl and len(ext_futs) < max_inflight_ext:
                try:
                    it = next(item_iter)
                except StopIteration:
                    exhausted = True
                    break
                rp = raw_path_for(it)
                fut = dl_pool.submit(download_drive_file, it["file_id"], rp)
                dl_futs[fut] = (it, rp)

        _submit_more_dl()

        while dl_futs or ext_futs:
            wait_set = set(dl_futs.keys()) | set(ext_futs.keys())
            done, _ = wait(wait_set, return_when=FIRST_COMPLETED, timeout=5.0)
            if not done:
                continue

            for fut in done:
                if fut in dl_futs:
                    it, rp = dl_futs.pop(fut)
                    try:
                        ok, msg = fut.result()
                    except Exception as e:
                        ok, msg = False, f"dl_exc:{type(e).__name__}: {e}"
                    if ok:
                        stats[f"dl_{msg}"] += 1
                        should_del = args.delete_after_extract or (
                            free_gb(DATA_DIR) < args.auto_cleanup_below_gb
                        )
                        op = landmark_path_for(it)
                        ef = ext_pool.submit(extract_single_video, (str(rp), str(op), it, should_del))
                        ext_futs[ef] = it
                    else:
                        stats["dl_error"] += 1
                        dl_errors.append({"file_id": it["file_id"], "rel_path": it["rel_path"], "error": msg})
                        pbar.update(1)
                elif fut in ext_futs:
                    it = ext_futs.pop(fut)
                    try:
                        res = fut.result()
                    except Exception as e:
                        res = {"status": "error", "error": f"ext_exc:{type(e).__name__}: {e}", "item": it}
                    st = res["status"]
                    stats[f"ext_{st}"] += 1
                    if st == "ok":
                        qual_count += 1
                        for k in ("frames", "pose_rate", "lh_rate", "rh_rate", "face_rate", "any_hand_rate"):
                            qual_sums[k] += res[k]
                    else:
                        ext_errors.append({
                            "file_id": it["file_id"],
                            "rel_path": it["rel_path"],
                            "status": st,
                            "error": res.get("error", ""),
                        })
                    pbar.update(1)

            _submit_more_dl()

            if pbar.n and pbar.n % 25 == 0 and qual_count > 0:
                pbar.set_postfix({
                    "ok": stats["ext_ok"],
                    "dl_err": stats["dl_error"],
                    "hand%": f"{100*qual_sums['any_hand_rate']/qual_count:.0f}",
                    "face%": f"{100*qual_sums['face_rate']/qual_count:.0f}",
                    "freeGB": f"{free_gb(DATA_DIR):.1f}",
                })

    pbar.close()
    elapsed = time.time() - t0

    report = {
        "elapsed_sec": round(elapsed, 1),
        "skipped_existing": skipped,
        "stats": dict(stats),
        "avg_quality": (
            {k: round(v / qual_count, 4) for k, v in qual_sums.items()} if qual_count else {}
        ),
        "dl_errors_count": len(dl_errors),
        "ext_errors_count": len(ext_errors),
        "dl_errors_sample": dl_errors[:50],
        "ext_errors_sample": ext_errors[:50],
    }
    report_path = DATA_DIR / "extraction_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== EXTRACTION COMPLETE ===")
    print(f"Elapsed: {elapsed/60:.1f} min | Stats: {dict(stats)}")
    if qual_count:
        print(
            f"Avg frames: {qual_sums['frames']/qual_count:.1f} | "
            f"Pose: {100*qual_sums['pose_rate']/qual_count:.1f}% | "
            f"Any hand: {100*qual_sums['any_hand_rate']/qual_count:.1f}% | "
            f"Face: {100*qual_sums['face_rate']/qual_count:.1f}%"
        )
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
