"""Score base vs LoRA generations. Runs fine on CPU / your 8 GB laptop GPU (CLIP is small).

Metrics (all CLIP-based, higher is better):
  prompt_align : cosine(CLIP text(prompt WITHOUT trigger), CLIP image)  -> did we keep content fidelity?
  style_sim    : cosine(CLIP image, centroid of training-image embeddings) -> did we learn the style?
  holdout_sim  : same as style_sim but against held-out style images (optional; guards against memorization)
  mem_max_sim  : max cosine to any single training image -> high values (>0.95) suggest memorization

Good result = style_sim up a lot, prompt_align roughly flat (small drop is normal).

Usage:
    python scripts/evaluate.py --gen outputs/gen --train data/train [--holdout data/holdout]
Outputs: outputs/report.md, outputs/results.json, outputs/grid.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MODEL = "openai/clip-vit-large-patch14"


def load_imgs(d):
    paths = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in EXTS)
    return paths, [Image.open(p).convert("RGB") for p in paths]


@torch.no_grad()
def img_emb(model, proc, imgs, dev, bs=16):
    out = []
    for i in range(0, len(imgs), bs):
        x = proc(images=imgs[i:i + bs], return_tensors="pt").to(dev)
        # explicit path: stable across transformers versions (get_*_features changed its return type)
        e = model.visual_projection(model.vision_model(pixel_values=x["pixel_values"]).pooler_output)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def txt_emb(model, proc, texts, dev):
    x = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(dev)
    e = model.text_projection(model.text_model(input_ids=x["input_ids"], attention_mask=x["attention_mask"]).pooler_output)
    return torch.nn.functional.normalize(e, dim=-1).cpu()


def summarize(v):
    return {"mean": float(np.mean(v)), "std": float(np.std(v))}


def make_grid(gen, prompts, seed, out):
    rows = []
    for pi in range(len(prompts)):
        pair = []
        for kind in ("base", "lora"):
            f = Path(gen) / kind / f"p{pi:02d}_s{seed}.png"
            if f.exists():
                pair.append(Image.open(f).convert("RGB").resize((256, 256)))
        if len(pair) == 2:
            rows.append(pair)
    if not rows:
        return
    grid = Image.new("RGB", (512, 256 * len(rows)))
    for r, (a, b) in enumerate(rows):
        grid.paste(a, (0, 256 * r))
        grid.paste(b, (256, 256 * r))
    grid.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="outputs/gen")
    ap.add_argument("--train", default="data/train")
    ap.add_argument("--holdout", default=None)
    ap.add_argument("--prompts", default="eval_prompts.json")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)

    cfg = json.load(open(args.prompts))
    prompts = cfg["prompts"]

    _, train_imgs = load_imgs(args.train)
    train_emb = img_emb(model, proc, train_imgs, dev)
    centroid = torch.nn.functional.normalize(train_emb.mean(0, keepdim=True), dim=-1)
    hold_emb = None
    if args.holdout and Path(args.holdout).exists():
        _, h = load_imgs(args.holdout)
        hold_emb = torch.nn.functional.normalize(img_emb(model, proc, h, dev).mean(0, keepdim=True), dim=-1)

    results = {}
    for kind in ("base", "lora"):
        paths, imgs = load_imgs(Path(args.gen) / kind)
        e = img_emb(model, proc, imgs, dev)
        idx = [int(p.name[1:3]) for p in paths]
        t = txt_emb(model, proc, [prompts[i] for i in idx], dev)  # prompt without trigger
        r = {
            "prompt_align": (e * t).sum(-1).numpy(),
            "style_sim": (e @ centroid.T).squeeze(-1).numpy(),
            "mem_max_sim": (e @ train_emb.T).max(-1).values.numpy(),
        }
        if hold_emb is not None:
            r["holdout_sim"] = (e @ hold_emb.T).squeeze(-1).numpy()
        results[kind] = {k: summarize(v) for k, v in r.items()}
        results[kind]["n"] = len(imgs)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    json.dump(results, open(out / "results.json", "w"), indent=2)
    make_grid(args.gen, prompts, cfg["seeds"][0], out / "grid.png")

    metrics = [k for k in results["base"] if k != "n"]
    lines = ["| metric | base | + LoRA | delta |", "|---|---|---|---|"]
    for m in metrics:
        b, l = results["base"][m]["mean"], results["lora"][m]["mean"]
        lines.append(f"| {m} | {b:.3f} | {l:.3f} | {l - b:+.3f} |")
    report = "\n".join(lines)
    (out / "report.md").write_text(report + f"\n\nn = {results['lora']['n']} images per arm\n")
    print(report)


if __name__ == "__main__":
    main()
