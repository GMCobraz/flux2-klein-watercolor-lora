"""Generate eval images with and without the LoRA, same prompts and seeds (run on the GPU box).

Usage:
    python scripts/generate.py --lora outputs/klein4b_style_lora.safetensors --trigger ZST7LE

Writes outputs/gen/base/*.png and outputs/gen/lora/*.png.
Base = plain prompt, no LoRA. LoRA = trigger word + prompt, LoRA loaded.
IMPORTANT: a LoRA trained on the *base* model must be evaluated on the base model:
    --model black-forest-labs/FLUX.2-klein-base-4B --steps 20 --guidance 4.0
Applying it to the distilled 4-step model (the default here) lost the style in our run.
"""
import argparse
import json
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline


def run(pipe, prompts, seeds, out, prefix, steps, guidance, size):
    out.mkdir(parents=True, exist_ok=True)
    for pi, prompt in enumerate(prompts):
        for s in seeds:
            g = torch.Generator("cuda").manual_seed(s)
            img = pipe(prompt=prefix + prompt, num_inference_steps=steps, guidance_scale=guidance,
                       height=size, width=size, generator=g).images[0]
            img.save(out / f"p{pi:02d}_s{s}.png")
            print("saved", out / f"p{pi:02d}_s{s}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    ap.add_argument("--prompts", default="eval_prompts.json")
    ap.add_argument("--out", default="outputs/gen")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=768)  # use 512 on a T4
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--offload", action="store_true", help="CPU offload (for 16 GB GPUs)")
    ap.add_argument("--skip-base", action="store_true", help="reuse existing base images")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    args = ap.parse_args()

    assert Path(args.lora).is_file(), f"LoRA file not found: {args.lora}"
    cfg = json.load(open(args.prompts))
    pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    pipe.enable_model_cpu_offload() if args.offload else pipe.to("cuda")
    out = Path(args.out)

    n_expected = len(cfg["prompts"]) * len(cfg["seeds"])
    if args.skip_base and len(list((out / "base").glob("*.png"))) >= n_expected:
        print("skipping base images (already generated)")
    else:
        run(pipe, cfg["prompts"], cfg["seeds"], out / "base", "", args.steps, args.guidance, args.size)
    pipe.load_lora_weights(args.lora, adapter_name="style")
    pipe.set_adapters(["style"], adapter_weights=[args.lora_scale])
    run(pipe, cfg["prompts"], cfg["seeds"], out / "lora", args.trigger + " ", args.steps, args.guidance, args.size)


if __name__ == "__main__":
    main()
