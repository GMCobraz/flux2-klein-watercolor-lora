"""Validate the training images and make sure every one has a caption starting with the trigger word.

Style-LoRA rule of thumb: captions describe CONTENT only (subject, setting), never the style,
so the trigger word absorbs the style.

Usage:
    python scripts/prepare_dataset.py --dir data/train --trigger ZST7LE
    python scripts/prepare_dataset.py --dir data/train --trigger ZST7LE --split-holdout 4

Missing captions are created as "<trigger> <TODO describe content>" so you can fill them in.
--split-holdout N moves N images to data/holdout (kept out of training for the eval).
"""
import argparse
import random
import shutil
from pathlib import Path

from PIL import Image

EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/train")
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--min-side", type=int, default=768)
    ap.add_argument("--split-holdout", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.dir)
    imgs = sorted(p for p in root.iterdir() if p.suffix.lower() in EXTS)
    if args.split_holdout:
        hold = root.parent / "holdout"
        hold.mkdir(exist_ok=True)
        random.Random(0).shuffle(imgs)
        for p in imgs[: args.split_holdout]:
            shutil.move(p, hold / p.name)
            if p.with_suffix(".txt").exists():
                shutil.move(p.with_suffix(".txt"), hold / p.with_suffix(".txt").name)
        imgs = imgs[args.split_holdout:]
        print(f"moved {args.split_holdout} images to {hold}")

    problems = 0
    for p in imgs:
        w, h = Image.open(p).size
        if min(w, h) < args.min_side:
            print(f"[warn] {p.name} is small ({w}x{h})")
            problems += 1
        cap = p.with_suffix(".txt")
        if not cap.exists():
            cap.write_text(f"{args.trigger} <TODO describe content, not style>")
            print(f"[new ] caption stub for {p.name}")
            problems += 1
        else:
            text = cap.read_text().strip()
            if "TODO" in text:
                print(f"[todo] {cap.name} still has a TODO")
                problems += 1
            elif not text.startswith(args.trigger):
                cap.write_text(f"{args.trigger} {text}")
                print(f"[fix ] prepended trigger to {cap.name}")

    n = len(imgs)
    print(f"\n{n} training images. Recommended: 15-40.")
    print("OK" if problems == 0 and 15 <= n <= 40 else f"{problems} issue(s) to review")


if __name__ == "__main__":
    main()
