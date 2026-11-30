# Advanced ML & DL — GANs Final Project

Brief: [GAN.pdf](GAN.pdf) · Deadline **Jan 10, 23:59** (iCorsi, one zip) · 30% of the final grade.
Study and development guide: **[PIPELINE.md](PIPELINE.md)**: phases, slides to read, exercise cells to reuse, what to discuss, checklists.

## Structure

| Notebook | Brief | Main course sources |
|---|---|---|
| [01_task1_data_exploration.ipynb](01_task1_data_exploration.ipynb) | Task 1: MNIST EDA | `GAN_solved`, `UMAP`, `visualization.pdf` |
| [02_evaluator_classifier.ipynb](02_evaluator_classifier.ipynb) | Metric for Tasks 2–3 (judge classifier + FID) | `BN_and_dropout_solved`, `02-Regularization.pdf`, `StyleGANs.pdf` (FID) |
| [03_task2_gan.ipynb](03_task2_gan.ipynb) | Task 2: GAN | `GAN_solved`, `GANs.pdf` pp. 3–22 |
| [04_task3_cgan.ipynb](04_task3_cgan.ipynb) | Task 3: conditional GAN | `GANs.pdf` pp. 23–26, notebook 03 |
| [05_task4_adain_style_transfer.ipynb](05_task4_adain_style_transfer.ipynb) | Task 4: AdaIN style transfer (Colab GPU) | `StyleTransferNetwork`, `StyleGANs.pdf` pp. 1–9 |

Run them in order: 03 and 04 load the judge saved by 02 (`checkpoints/mnist_classifier.pt`).
Every notebook is self-contained (no shared `.py`), so each one runs on its own in Colab.

Folders created at runtime: `data/` (datasets), `checkpoints/` (weights), `figures/` (saved plots). Leave all three out of the zip.

## Conventions in the skeletons

- `# TODO` marks what you implement. Everything else is code from the brief or the exercises, with the source cell cited.
- Markdown cells with *Comment:* list the questions your text should answer. That text is what grading criterion (iii) looks at.
- Images stay in `[-1, 1]` everywhere (brief: "keep real and generated images on the same scale").

## Setup

Anaconda and Colab already have every package used here except `umap-learn` (notebook 01): `pip install umap-learn`.

## Submission

```bash
zip GAN_final.zip *.ipynb README.md
```
