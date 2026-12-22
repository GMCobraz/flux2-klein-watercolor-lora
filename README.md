# Watercolor Style LoRA for FLUX.2 [klein] 4B

![License: MIT](https://img.shields.io/badge/code%20license-MIT-blue)
![Base model: Apache 2.0](https://img.shields.io/badge/base%20model-Apache%202.0-green)
![Data: CC0](https://img.shields.io/badge/data-CC0%20museum%20open%20access-lightgrey)

A LoRA fine-tune of [FLUX.2 [klein] 4B](https://github.com/black-forest-labs/flux2) on 37 public-domain watercolor
images, with a reproducible paired evaluation against the base model. Training ran entirely on a free Kaggle T4 GPU.

The repository documents three runs, including the failed first attempt. The central result is a measured
trade-off: every LoRA setting that produced a visible style also reduced how well the model followed the prompt.

![Base model (left) vs base + LoRA (right), run v3](results/v3_step800_scale1.25/grid.png)

*Same prompts and seeds. Left: base model. Right: base + LoRA (run v3, step 800, LoRA scale 1.25).*

## Contents

[Project summary](#project-summary) · [Results](#results) · [Key findings](#key-findings) ·
[Repository layout](#repository-layout) · [Dataset and licenses](#dataset-and-licenses) ·
[Reproducing the results](#reproducing-the-results) · [Evaluation design](#evaluation-design) ·
[Limitations](#limitations) · [Credits](#credits)

## Project summary

| | |
|---|---|
| **Task** | Teach FLUX.2 [klein] 4B a watercolor-illustration style with a LoRA and a trigger word (`ZST7LE`) |
| **Base model** | `black-forest-labs/FLUX.2-klein-base-4B` (undistilled; 20 steps, guidance 4) |
| **Training data** | 37 public-domain watercolors (The Met and Cleveland Museum of Art open access), content-only captions |
| **Method** | LoRA rank 32, learning rate 2e-4, bf16, qfloat8 base weights, [ai-toolkit](https://github.com/ostris/ai-toolkit) |
| **Hardware** | Free Kaggle T4 (16 GB VRAM, about 30 GB RAM); about 4.5 hours for 800 steps |
| **Evaluation** | CLIP ViT-L/14 metrics on fixed prompts and seeds, base model as control arm |
| **Outcome** | A visible but mild illustration style that keeps most prompts intact; stronger styles overfit |

## Results

All metrics are measured on the base model with and without the LoRA. Each arm has 8 prompts with one seed, so
differences of a few hundredths may be within noise.

| Run | Setup | LoRA scale | prompt_align | style_sim | holdout_sim | mem_max_sim |
|---|---|---|---|---|---|---|
| Base model | none | n/a | 0.286 | 0.568 | 0.533 | 0.571 |
| [Run 1](results/run1_old_data_distilled/) | 20 mixed images, rank 16, lr 1e-4; evaluated on the distilled model | 1.0 | -0.006 | +0.010 | +0.009 | +0.008 |
| [v2](results/v2_step750_scale0.7/) | 37 cleaned images, rank 32, lr 2e-4; step 750 | 0.7 | -0.090 | +0.195 | +0.190 | +0.151 |
| [v3](results/v3_step800_scale1.25/) | same recipe; step 800 | 1.25 | -0.039 | +0.081 | +0.068 | +0.070 |

Values for the LoRA rows are deltas against the base model (LoRA minus base). Run 1 used a different image set,
so it has its own base values (0.290 / 0.539 / 0.527 / 0.518).

**Interpretation**

- **v3 is the recommended configuration.** All eight evaluation prompts remain recognizable, rendered in a pale,
  hazy, painted-illustration look. Two errors remain: the fox prompt yields two foxes, and the astronaut is
  missing from the market scene.
- **v2 has a stronger style at a higher cost.** Style similarity rises by 0.195, but prompt alignment falls by 0.09
  and maximum similarity to a single training image rises by 0.15. In the [v2 grid](results/v2_step750_scale0.7/grid.png),
  several prompts collapse into the same statue and tower shapes from the training set.
- **v2 and v3 lie on the same trade-off curve.** Style gained per unit of prompt alignment lost is about 2.2 for v2 and
  2.1 for v3. v3 is a gentler operating point, not a better method.
- **The result is not true watercolor.** v3 reads as soft, muted gouache or illustration rather than transparent
  washes on paper.

## Key findings

1. **Evaluate on the model the LoRA was trained on.** The LoRA was trained on the undistilled base model. Evaluated
   on the distilled 4-step model it had no measurable effect (run 1, all deltas about 0.01). On the base model the style appeared.
2. **Data consistency dominated.** Run 1 mixed pencil, ink and Persian-style pieces with mounts, frames and
   signatures, and the style only appeared at LoRA scale of about 3, with the composition damaged. The rebuilt set
   (consistent transparent watercolors, borders cropped, content-only captions) changed the learning rate and rank
   at the same time, so the individual contributions were not separated.
3. **The style switches on abruptly, then overfits.** In v2 there was no style at step 500 and a strong,
   prompt-overriding one at step 750. v3 saved a checkpoint and a fixed-seed sample every 100 steps to locate the onset.
4. **Run-to-run variance is substantial.** v3 repeated v2's recipe, but its style arrived later and weaker. With one
   run per recipe, recipe effects and seed effects cannot be separated.
5. **Hardware constraints shaped the setup.** fp16 training on the T4 produced NaN loss; the T4 has no native bf16, so
   bf16 runs through a slow fallback (about 20 s/step). Free Colab (about 13 GB RAM) was killed while loading the text
   encoder, while Kaggle's T4 worked at roughly 10-11 GB VRAM using qfloat8 quantization and `low_vram`.

## Repository layout

```
configs/
  klein4b_style_t4_v2.yaml     run v2: rank 32, lr 2e-4, 1000 steps, checkpoint every 250
  klein4b_style_t4_v3.yaml     run v3: same recipe, 800 steps, checkpoint and fixed-seed sample every 100
notebooks/
  kaggle_train.ipynb           train and evaluate on a free Kaggle T4 (the notebook used for v3)
scripts/
  prepare_dataset.py           validate images and captions, enforce the trigger word
  generate.py                  base vs LoRA images with identical prompts and seeds
  evaluate.py                  CLIP metrics -> report.md, results.json, grid.png
  check_ckpt.py                flag NaN/Inf in saved LoRA files
data/
  train/                       37 training images and captions
  holdout/                     8 images used only for holdout_sim
  SOURCES.md                   title, artist and source URL for every included image
eval_prompts.json              8 evaluation prompts (none appear in training captions)
results/                       report.md and grid.png for each run
```

## Dataset and licenses

**Images.** Public-domain works from two open-access programs that publish under CC0:
[The Met Open Access](https://www.metmuseum.org/about-the-met/policies-and-documents/open-access) and the
[Cleveland Museum of Art Open Access](https://www.clevelandart.org/open-access). Every included image is listed with
title, artist, date and source URL in [data/SOURCES.md](data/SOURCES.md). Mounts, labels and signatures were cropped
and the images resized. Captions describe content only, with no style words, and begin with the trigger word.

**Included in this repository.** All 37 training images (27 from the Met, 10 from Cleveland) and the 8 holdout images used
for the `holdout_sim` metric, each with its source page in [data/SOURCES.md](data/SOURCES.md). The Met images were
matched to their object records through the Met Collection API, and every record is flagged public domain.

**Code.** MIT, see [LICENSE](LICENSE).

**Models (not redistributed).**

- `black-forest-labs/FLUX.2-klein-base-4B` is Apache 2.0 according to the
  [FLUX.2 repository](https://github.com/black-forest-labs/flux2), as is the distilled `FLUX.2-klein-4B`. The 9B
  variants use a non-commercial license and are not used here.
- Training uses [ai-toolkit](https://github.com/ostris/ai-toolkit) and evaluation uses OpenAI's CLIP ViT-L/14 through
  `transformers`. Check each project's license before building on them.
- The trained LoRA is a derivative of the base model and is not included in this repository.

**Generated images** in `results/` document the evaluation only.

## Reproducing the results

**Requirements:** a Kaggle account (free), a Hugging Face account with a read token, about 4.5 hours of T4 time. Keep
the trigger word `ZST7LE` at the start of every prompt.

1. **Validate the data locally.**
   ```bash
   pip install pillow
   python scripts/prepare_dataset.py --dir data/train --trigger ZST7LE
   ```
   The script should end with `OK`. It creates missing caption stubs and prepends the trigger word.
2. **Create a Kaggle dataset.** Upload `configs/`, `scripts/`, `data/`, and `eval_prompts.json` as a private dataset.
   The notebook locates it by searching `/kaggle/input` for `configs/klein4b_style_t4_v3.yaml`.
3. **Add your Hugging Face token** as a Kaggle Secret named `HF_TOKEN`. Never paste a token into a notebook.
4. **Train.** Open `notebooks/kaggle_train.ipynb`, select the T4 accelerator, attach the dataset, and run the cells in
   order. The notebook installs ai-toolkit, patches the config paths, validates the data and trains. It saves a
   fixed-seed sample and a checkpoint every 100 steps.
5. **Select a checkpoint.** Choose the first step where the style shows while the prompt content is still intact. The
   final step is saved without a step suffix (`klein4b_style_lora_v3.safetensors`). The reported run used step 800 at
   LoRA scale 1.25.
6. **Evaluate on the base model**, using the notebook cells or by hand:
   ```bash
   python scripts/generate.py --lora <checkpoint.safetensors> --trigger ZST7LE \
     --prompts eval_prompts.json --out outputs/gen \
     --model black-forest-labs/FLUX.2-klein-base-4B --steps 20 --guidance 4.0 \
     --dtype bfloat16 --offload --size 512 --lora-scale 1.25

   pip install -r requirements-eval.txt
   python scripts/evaluate.py --gen outputs/gen --train data/train --holdout data/holdout --out outputs
   ```
   The reported numbers use one seed per prompt, as the notebook does. Generation on a T4 takes several minutes per image.
7. **Save outputs before the session ends.** Zip `backup/` (checkpoints, samples, config) and download it, or use
   Save Version.

Exact numbers will differ between runs. Training in bf16 on a T4 is not bit-reproducible, the data order is random,
and runs v2 and v3 already disagree on when the style appears.

## Evaluation design

| Metric | Question it answers |
|---|---|
| `style_sim` | Do outputs move toward the training style? (CLIP similarity to the training-set centroid) |
| `prompt_align` | Is the prompt still followed? (CLIP text-image similarity, trigger word excluded) |
| `holdout_sim` | Does the style transfer beyond the training images? (similarity to held-out style images) |
| `mem_max_sim` | Is a training image being copied? (maximum similarity to any single training image) |

Fixed prompts and seeds with the base model as control arm make the comparison paired. CLIP is a coarse proxy for
style: `style_sim` also rises when the model copies training content, so `mem_max_sim` and the image grids are
part of the evidence.

## Limitations

- Eight images per arm and one seed per prompt; no confidence intervals.
- The checkpoint and LoRA scale were selected after viewing a few sample images, so they are tuned on a small sample.
- The output is a pale illustration style rather than clean watercolor, and prompt fidelity drops as style strength rises.
- Data and hyperparameters changed together between run 1 and v2, so their separate effects were not measured.
- There is no human preference study. A blind A/B comparison would be the natural next check.

## Credits

Images: The Metropolitan Museum of Art and the Cleveland Museum of Art (open access, CC0). Model: Black Forest Labs.
Training framework: ai-toolkit by Ostris.
