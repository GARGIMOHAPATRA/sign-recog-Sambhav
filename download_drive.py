"""Fast parallel crawler and manifest builder for the public Google Drive dataset.

Uses Google Drive's embeddedfolderview endpoint so we can traverse all 16
category folders and 169+ class folders cleanly with zero 50-file pagination cap
on individual class folders.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import requests
from tqdm import tqdm

from config import DRIVE_FOLDER_ID, MANIFEST_PATH, VIDEO_EXTENSIONS

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

_ENTRY_RE = re.compile(
    r'id="entry-([a-zA-Z0-9_-]+)".*?<a[^>]+href="([^"]+)"[^>]*>.*?class="flip-entry-title">([^<]+)</div>',
    re.DOTALL,
)


def list_folder(folder_id: str, retries: int = 3) -> List[dict]:
    """Return child items [{id, name, is_folder}] of a public Drive folder."""
    url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            items = []
            for m in _ENTRY_RE.finditer(r.text):
                item_id = m.group(1)
                href = m.group(2)
                name = html_lib.unescape(m.group(3)).strip()
                items.append({
                    "id": item_id,
                    "name": name,
                    "is_folder": "/folders/" in href,
                })
            return items
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to list folder {folder_id}: {last_err}")


def sanitize_name(name: str) -> str:
    """Make a safe Windows folder/file component while staying human-readable."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name.strip())
    return cleaned.strip(". ") or "unnamed"


def crawl_drive(root_id: str, workers: int = 8) -> List[dict]:
    """Recursively discover all video files under root_id."""
    print(f"Crawling Google Drive root: {root_id}")
    root_items = list_folder(root_id)
    categories = [it for it in root_items if it["is_folder"]]
    print(f"Found {len(categories)} top-level category folders.")

    # Step 1: Discover all subfolders (class folders) in parallel
    class_tasks: List[Tuple[str, str, str]] = []  # (category_name, class_name, folder_id)
    videos: List[dict] = []

    def _scan_category(cat: dict):
        children = list_folder(cat["id"])
        return cat["name"], children

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_scan_category, cat) for cat in categories]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Scanning categories"):
            cat_name, children = fut.result()
            for ch in children:
                if ch["is_folder"]:
                    class_tasks.append((cat_name, ch["name"], ch["id"]))
                else:
                    ext = Path(ch["name"]).suffix.lower()
                    if ext in VIDEO_EXTENSIONS:
                        videos.append({
                            "file_id": ch["id"],
                            "category": cat_name,
                            "label": cat_name,
                            "filename": ch["name"],
                            "rel_path": f"{sanitize_name(cat_name)}/{sanitize_name(ch['name'])}",
                        })

    print(f"Found {len(class_tasks)} class folders (plus {len(videos)} direct videos).")

    # Step 2: Scan each class folder (and nested folders if any) in parallel
    nested_queue: List[Tuple[str, str, str]] = []

    def _scan_class(task: Tuple[str, str, str]):
        cat_name, cls_name, folder_id = task
        return cat_name, cls_name, list_folder(folder_id)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_scan_class, t) for t in class_tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Scanning class folders"):
            cat_name, cls_name, children = fut.result()
            for ch in children:
                if ch["is_folder"]:
                    nested_queue.append((cat_name, f"{cls_name}__{ch['name']}", ch["id"]))
                else:
                    ext = Path(ch["name"]).suffix.lower()
                    if ext in VIDEO_EXTENSIONS:
                        videos.append({
                            "file_id": ch["id"],
                            "category": cat_name,
                            "label": cls_name,
                            "filename": ch["name"],
                            "rel_path": (
                                f"{sanitize_name(cat_name)}/"
                                f"{sanitize_name(cls_name)}/"
                                f"{sanitize_name(ch['name'])}"
                            ),
                        })

    # Step 3: Handle any deeper nesting just in case
    while nested_queue:
        batch = nested_queue
        nested_queue = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_scan_class, t) for t in batch]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="Scanning nested folders"):
                cat_name, cls_name, children = fut.result()
                for ch in children:
                    if ch["is_folder"]:
                        nested_queue.append((cat_name, f"{cls_name}__{ch['name']}", ch["id"]))
                    else:
                        ext = Path(ch["name"]).suffix.lower()
                        if ext in VIDEO_EXTENSIONS:
                            videos.append({
                                "file_id": ch["id"],
                                "category": cat_name,
                                "label": cls_name,
                                "filename": ch["name"],
                                "rel_path": (
                                    f"{sanitize_name(cat_name)}/"
                                    f"{sanitize_name(cls_name)}/"
                                    f"{sanitize_name(ch['name'])}"
                                ),
                            })

    videos.sort(key=lambda x: (x["category"], x["label"], x["filename"]))
    return videos


def print_summary(videos: List[dict]) -> None:
    cat_counts = Counter(v["category"] for v in videos)
    label_counts = Counter((v["category"], v["label"]) for v in videos)
    print("\n=== DATASET MANIFEST SUMMARY ===")
    print(f"Total videos:  {len(videos)}")
    print(f"Total classes: {len(label_counts)}")
    print(f"Categories:    {len(cat_counts)}")
    for cat, cnt in sorted(cat_counts.items()):
        n_cls = sum(1 for (c, _l) in label_counts if c == cat)
        print(f"  {cat:<28} {n_cls:>3} classes   {cnt:>5} videos")
    counts = sorted(label_counts.values())
    if counts:
        print(f"Videos/class: min={counts[0]}, median={counts[len(counts)//2]}, max={counts[-1]}")
    # Check for duplicate class names across different categories
    name_to_cats = {}
    for c, l in label_counts:
        name_to_cats.setdefault(l, []).append(c)
    dups = {k: v for k, v in name_to_cats.items() if len(v) > 1}
    if dups:
        print(f"Duplicate class names across categories ({len(dups)}): {dups}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args()

    videos = crawl_drive(DRIVE_FOLDER_ID, workers=args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(videos, f, indent=2, ensure_ascii=False)
    print_summary(videos)
    print(f"\nSaved manifest to: {args.out}")


if __name__ == "__main__":
    main()
