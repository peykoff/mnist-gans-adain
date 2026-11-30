# GAN final project — Advanced ML & DL (SUPSI)

Graded course project: MNIST GAN, conditional GAN, AdaIN style transfer. Brief: `GAN.pdf` (or `theory_md/00_project_brief.md`). Deadline **Jan 10, 23:59**. Graded on correct code, exploratory analysis, quality of comments/findings, scientific correctness — not on final performance. Submit notebooks only (zip). The brief forbids sharing code with other students: keep the repo private.

## Rules

- **Only course material.** Every concept must come from the lecture slides or the exercise notebooks. The research papers in the course folder (`styleGAN`, `StyleGAN2`, `StyleGAN3`, `style_transfer_network`) are not a source of techniques; a paper detail is OK only if simple (e.g. the FID formula behind the slide's mention of FID). Don't name paper authors. The "Avoid" list in `PIPELINE.md` is binding.
- **Cite PDF page numbers**, not slide footers: `GANs.pdf` p. N = footer N+48 (up to footer 71, which appears on p. 23 and 24; footer N+47 after), `StyleGANs.pdf` p. N = footer N+87.
- **Look things up locally** (git-ignored, not in the repo):
  - `theory_md/` — every Theory PDF and the brief as markdown, one `## p. N` section per page, slide images in `theory_md/img/`. Start from `theory_md/README.md` (topic → pages, key formulas transcribed correctly; extracted math is garbled).
  - `exercises_md/` — every exercise notebook as markdown; `Cell [N]` = the 0-based index cited in PIPELINE.md and the notebooks.
- Reuse exercise code as much as possible and cite the source cell in a comment.

## How we work

The user studies the project step by step. For each notebook section: a markdown cell (what and why, with slide/cell references) → code → an **Observations** cell written from the *actual* outputs (run the notebook, read the numbers and look at the saved figures first). The user rewrites observations in their own words before submitting.

Run a notebook: `jupyter nbconvert --to notebook --execute --inplace <nb>.ipynb` (outputs stay in the file). Each notebook is self-contained (no shared `.py`), so each runs alone on Colab.

## Conventions

- Images always in **[-1, 1]** (brief's `Normalize((0.5,), (0.5,))`, `Tanh` generators, plots with `vmin=-1, vmax=1`).
- Judge classifier (notebook 02): MLP + BN + Dropout from `BN_and_dropout_solved` cell 64, 98.39% test accuracy, saved to `checkpoints/mnist_classifier.pt`. Notebooks 03/04 load it.
- FID protocol: features = judge's penultimate layer; always **10 000** generated images vs the 10 000 real test images; real-vs-real baseline **0.105**. Report the predicted-label histogram too: it shows *which* classes are missing, while only FID catches collapse inside a class.
- Task 4: Step A = class optimization loop, only the content target becomes `AdaIN(f(c), f(s))` at `block4_conv1`; Step B = frozen VGG → AdaIN → trained decoder (no normalization layers, `StyleGANs.pdf` p. 9), style loss = class Gram loss. No α trade-off / style interpolation (paper-only).

## Status (update when a step finishes)

- [x] `01_task1_data_exploration.ipynb` — done, executed
- [x] `02_evaluator_classifier.ipynb` — done, executed
- [ ] `03_task2_gan.ipynb` — skeleton (judge/FID cell already filled) ← **next**
- [ ] `04_task3_cgan.ipynb` — skeleton (judge/FID cell already filled)
- [ ] `05_task4_adain_style_transfer.ipynb` — skeleton (run on Colab GPU)
