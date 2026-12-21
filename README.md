# GANs and AdaIN style transfer on MNIST and paintings

Final project of **Advanced Machine Learning & Deep Learning** (SUPSI). Four tasks: explore MNIST, train a GAN, condition it on the digit label, and build an AdaIN style-transfer network.
Everything is built from the course slides and exercise notebooks; the source of each piece of code is cited in the notebooks.

<p align="center">
  <img src="assets/cgan_samples_per_class.png" width="48%" alt="Conditional GAN: 16 samples for each digit 0–9">
  <img src="assets/adain_decoder_grid.jpg" width="48%" alt="AdaIN decoder: 4 photos never seen in training, stylized with 5 paintings">
</p>
<p align="center"><sub>Left: conditional GAN, one row per requested digit. Right: AdaIN decoder on photos and paintings it never saw in training.</sub></p>

## Results at a glance

| Task | Notebook | Main result |
|---|---|---|
| 1 · Data exploration | [01_task1_data_exploration](01_task1_data_exploration.ipynb) | balanced classes (9–11%), images in [−1, 1], confusable pairs 4–9, 7–9, 3–5–8 |
| Metric for Tasks 2–3 | [02_evaluator_classifier](02_evaluator_classifier.ipynb) | judge classifier **98.39%** test accuracy; FID in its feature space, real-vs-real baseline **0.105** |
| 2 · GAN | [03_task2_gan](03_task2_gan.ipynb) | dense GAN, 50 epochs: **FID 2.97**, all 10 digits; DCGAN, 20 epochs: FID 4.18 |
| 3 · Conditional GAN | [04_task3_cgan](04_task3_cgan.ipynb) | **98.1%** of samples show the requested digit (judge on real digits: 98.4%), **FID 0.257** |
| 4 · AdaIN style transfer | [05_task4_adain_style_transfer](05_task4_adain_style_transfer.ipynb) | one decoder for any painting, **110 ms** per image, works on 2 of 3 unseen paintings |

## Task 1 · Exploring MNIST

60 000 training images, 10 balanced classes, 81% of the pixels are pure background. The UMAP projection separates most digits but keeps 4, 7 and 9 (and 3, 5, 8) close together: these pairs come back later as the generators' typical mistakes.

<p align="center"><img src="assets/task1_pca_umap.png" width="80%" alt="PCA and UMAP projections of 5000 MNIST images"></p>

## Measuring a generator

A GAN's losses say who is winning between D and G, not how good the images are. Notebook 02 trains a **judge classifier** (MLP + BatchNorm + Dropout, from the exercises) and uses it three ways:

- the **predicted-label histogram** shows which digits are missing (mode collapse);
- **label accuracy** checks that the conditional GAN draws the digit it was asked for;
- **FID** in the judge's 100-d feature space compares the whole distribution with the real test set. Sanity checks: it grows steadily with added noise, and jumps to 77.6 when every image is a 1.

Protocol: always 10 000 generated vs 10 000 real images (FID is biased at small N: 1.59 at N = 500 for real vs real).

## Task 2 · GAN

A dense GAN (100 → 256 → 512 → 784) trained for 50 epochs. The same 16 latent vectors at epochs 0, 1, 25 and 50:

<p align="center"><img src="assets/gan_progress.png" width="90%" alt="Samples from fixed noise at epochs 0, 1, 25, 50"></p>

At epoch 1 every vector gives the same blob (**complete mode collapse**); by epoch 10 one digit is more than half of the output; by epoch 50 all ten digits appear, with a residual imbalance (19.4% ones, 5.9% fives). FID keeps falling until the end, so longer training would still help.

<p align="center">
  <img src="assets/gan_final_grid.png" width="40%" alt="64 samples from fresh noise after 50 epochs">
  <img src="assets/gan_fid_over_training.png" width="55%" alt="FID during training, log scale">
</p>

A convolutional DCGAN reaches FID 4.18 in 20 epochs (the dense GAN: 17.6 at the same point) and has no salt-and-pepper dots, but each epoch costs about 4× more.

## Task 3 · Conditional GAN

The one-hot label is concatenated to the input of both G and D. The first attempt, with Task 2's networks, **collapsed** on two seeds: D won and G ignored the label. A short experiment showed that **BatchNorm in the generator** (a DCGAN guideline) fixes it, while weakening D with Dropout doesn't.

The final cGAN draws the requested digit 98.1% of the time and keeps the variety of handwriting inside each class (diversity ratio 0.94–1.01 vs real). Keeping z fixed and moving the label changes the digit but not the handwriting:

<p align="center"><img src="assets/cgan_interp_label.png" width="70%" alt="Label interpolation with fixed noise: 4→9, 3→5, 7→9, 1→0"></p>

Its mistakes are mostly clean images of a neighbouring digit (4→9, 5→6, 7→9), the same pairs found in Task 1.

## Task 4 · AdaIN style transfer

**AdaIN** gives the content's VGG features the per-channel mean and standard deviation of the style's:
AdaIN(x, y) = σ(y) · (x − μ(x)) / σ(x) + μ(y).

**Step A: optimization.** The class style-transfer loop, with the content target replaced by AdaIN(f(content), f(style)). Compared with the class baseline, the dog stays sharper and the style becomes fine strokes. The ablation (right) uses *no style loss at all* and is already stylized: the style lives in those channel statistics.

<p align="center"><img src="assets/adain_step_a.jpg" width="85%" alt="Content, style, class baseline, Step A and Step A without style loss"></p>

**Step B: a trained decoder.** Frozen VGG encoder → AdaIN → decoder, trained once (3 000 iterations, 48 min on an Apple GPU) on Caltech101 photos and 13 paintings. Kandinsky's *Composition 7*, *The Scream* and *The Great Wave* were held out to test unseen styles.

Does the output really depend on the style? Each output (row) should be closest to its own painting (column):

<p align="center"><img src="assets/adain_style_dependence.png" width="60%" alt="Distance of each output to each style"></p>

It is in 5 of 6 cases, including 2 of the 3 unseen paintings. The Great Wave fails: its blue is lost. After only 300 iterations the decoder ignored the style entirely, so training length mattered most.

Against the class notebook's pretrained per-style networks (top), our single decoder (bottom) keeps the content better but stylizes less: it transfers colours and fine texture, not the painting's large shapes.

<p align="center"><img src="assets/adain_vs_fast_style_transfer.jpg" width="90%" alt="Class TransformerNet vs AdaIN decoder on 4 styles"></p>

| Method | Time per image | Styles |
|---|---|---|
| optimization, Gram loss (class) | ~3 min | any |
| Step A: optimization, AdaIN target | ~3 min | any |
| fast style transfer (class) | 41 ms | one network per style |
| **Step B: encoder → AdaIN → decoder** | **110 ms** | **any, trained once** |

## Running the notebooks

Run them in order: 03 and 04 load the judge saved by 02 (`checkpoints/mnist_classifier.pt`). Each notebook is self-contained (no shared `.py`) and runs on Colab or locally (CUDA, Apple MPS or CPU).

```bash
pip install umap-learn   # the only package not in Anaconda / Colab (notebook 01)
jupyter nbconvert --to notebook --execute --inplace 03_task2_gan.ipynb
```

Approximate times on an Apple GPU: 03 ≈ 13 min, 04 ≈ 15 min, 05 ≈ 1 h (set `TRAIN_DECODER = False` to reuse the saved decoder).
Folders created at runtime: `data/`, `checkpoints/`, `figures/` (git-ignored). `assets/` holds the images of this README.

Project brief: [GAN.pdf](GAN.pdf) · development guide: [PIPELINE.md](PIPELINE.md).

## Submission

```bash
zip GAN_final.zip *.ipynb README.md
```
